# ---------------------------------------------------------------------------
# PROTOTYPE / EXPLORATORY SCRIPT -- NOT PART OF THE MANUSCRIPT PIPELINE.
# Kept for provenance only: the outputs of this script are not reported in the
# paper, and its input handling may differ from the frozen pipeline.  Every
# number in the manuscript comes from src/01_splits -> src/03_probe/
# tune_validation.py -> src/03_probe/evaluate_selected.py.  The same note is in
# README.md, section "Notes and caveats".
# ---------------------------------------------------------------------------

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression

from qmap.benchmark import DBAASPDataset, QMAPBenchmark

SPECIES = "Escherichia coli"
CACHE = Path("cache")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

X = np.load(CACHE / "embeddings.npy").astype(np.float64)
sequences = json.loads((CACHE / "sequences.json").read_text())
seq_to_idx = {s: i for i, s in enumerate(sequences)}

dataset = (
    DBAASPDataset()
    .with_bacterial_targets([SPECIES])
    .with_canonical_only()
    .with_l_aa_only()
    .with_terminal_modification(False, False)
)

candidate_sequences = dataset.sequences
candidate_idx = np.array([seq_to_idx[s] for s in candidate_sequences])
candidate_y = np.array([
    sample.targets[SPECIES].consensus
    for sample in dataset
], dtype=np.float64)
candidate_y = np.log10(candidate_y)

ks = [8, 16, 32, 64, 128, 256, 512]
rows = []

for split in range(5):
    print(f"运行 split {split}...")

    benchmark = (
        QMAPBenchmark(split)
        .with_bacterial_targets([SPECIES])
        .with_canonical_only()
        .with_l_aa_only()
        .with_terminal_modification(False, False)
        .with_length_range(None, 100)
    )

    train_mask = benchmark.get_train_mask(candidate_sequences)

    X_train = X[candidate_idx[train_mask]]
    y_train = candidate_y[train_mask]

    test_sequences = benchmark.sequences
    test_idx = np.array([seq_to_idx[s] for s in test_sequences])
    X_test = X[test_idx]

    max_k = min(X_train.shape[0], X_train.shape[1])
    pca = PCA(n_components=max_k, svd_solver="full")
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)

    for k in ks:
        print(f"  保留前 {k} 个主成分")

        model = LinearRegression()
        model.fit(X_train_pca[:, :k], y_train)

        pred = model.predict(X_test_pca[:, :k])

        predictions = [
            {SPECIES: float(value)}
            for value in pred
        ]

        result = benchmark.compute_metrics(predictions)[SPECIES].dict()
        result["split"] = split
        result["k"] = k
        result["n_train"] = len(y_train)
        result["n_test"] = len(test_sequences)
        rows.append(result)

results = pd.DataFrame(rows)
results.to_csv(OUT / "pc_retention_results.csv", index=False)

summary = (
    results
    .groupby("k")[["rmse", "mae", "r2", "spearman", "kendalls_tau", "pearson"]]
    .agg(["mean", "std"])
)
summary.to_csv(OUT / "pc_retention_summary.csv")

print("\n主成分保留实验完成")
print("详细结果:", OUT / "pc_retention_results.csv")
print("汇总结果:", OUT / "pc_retention_summary.csv")
print(summary)
