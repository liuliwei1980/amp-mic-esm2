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
from sklearn.linear_model import Ridge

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

ks = [16, 32, 64, 128, 256]
alphas = [0.1, 1.0, 10.0]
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

    for k in ks:
        for whiten, method in [
            (False, "PCA_no_whiten_Ridge"),
            (True, "PCA_whiten_Ridge"),
        ]:
            pca = PCA(
                n_components=k,
                whiten=whiten,
                svd_solver="full"
            )

            X_train_new = pca.fit_transform(X_train)
            X_test_new = pca.transform(X_test)

            for alpha in alphas:
                model = Ridge(alpha=alpha, solver="svd")
                model.fit(X_train_new, y_train)
                pred = model.predict(X_test_new)

                predictions = [{SPECIES: float(v)} for v in pred]
                result = benchmark.compute_metrics(predictions)[SPECIES].dict()

                result["split"] = split
                result["k"] = k
                result["alpha"] = alpha
                result["method"] = method
                rows.append(result)

results = pd.DataFrame(rows)
results.to_csv(OUT / "ridge_whitening_results.csv", index=False)

summary = (
    results
    .groupby(["k", "alpha", "method"])[
        ["rmse", "mae", "r2", "spearman", "kendalls_tau", "pearson"]
    ]
    .agg(["mean", "std"])
)
summary.to_csv(OUT / "ridge_whitening_summary.csv")

print("\nRidge白化对照实验完成")
print("详细结果:", OUT / "ridge_whitening_results.csv")
print("汇总结果:", OUT / "ridge_whitening_summary.csv")
print(summary)
