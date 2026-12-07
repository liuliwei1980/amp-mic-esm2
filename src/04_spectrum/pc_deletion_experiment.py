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
candidate_y = np.log10(np.array([
    sample.targets[SPECIES].consensus
    for sample in dataset
], dtype=np.float64))

remove_ks = [0, 8, 16, 32, 64, 128]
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

    test_idx = np.array([seq_to_idx[s] for s in benchmark.sequences])
    X_test = X[test_idx]

    max_k = min(X_train.shape[0], X_train.shape[1])
    pca = PCA(n_components=max_k, svd_solver="full")
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)

    for remove_k in remove_ks:
        print(f"  删除前 {remove_k} 个主成分")

        if remove_k == 0:
            train_use = X_train_pca
            test_use = X_test_pca
        else:
            train_use = X_train_pca[:, remove_k:]
            test_use = X_test_pca[:, remove_k:]

        model = LinearRegression()
        model.fit(train_use, y_train)
        pred = model.predict(test_use)

        predictions = [{SPECIES: float(v)} for v in pred]
        result = benchmark.compute_metrics(predictions)[SPECIES].dict()

        result["split"] = split
        result["remove_k"] = remove_k
        result["n_train"] = len(y_train)
        rows.append(result)

results = pd.DataFrame(rows)
results.to_csv(OUT / "pc_deletion_results.csv", index=False)

summary = (
    results
    .groupby("remove_k")[["rmse", "mae", "r2", "spearman", "kendalls_tau", "pearson"]]
    .agg(["mean", "std"])
)
summary.to_csv(OUT / "pc_deletion_summary.csv")

print("\n主成分删除实验完成")
print("详细结果:", OUT / "pc_deletion_results.csv")
print("汇总结果:", OUT / "pc_deletion_summary.csv")
print(summary)
