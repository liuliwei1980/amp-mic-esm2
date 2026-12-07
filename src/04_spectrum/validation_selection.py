# ---------------------------------------------------------------------------
# PROTOTYPE / EXPLORATORY SCRIPT -- NOT PART OF THE MANUSCRIPT PIPELINE.
# Kept for provenance only: the outputs of this script are not reported in the
# paper, and its input handling may differ from the frozen pipeline.  Every
# number in the manuscript comes from src/01_splits -> src/03_probe/
# tune_validation.py -> src/03_probe/evaluate_selected.py.  The same note is in
# README.md, section "Notes and caveats".
# ---------------------------------------------------------------------------
# NOTE: uses sklearn.model_selection.train_test_split (random 80/20 inner
# split), NOT the QMAP homology-aware inner split used for every reported
# result (src/01_splits/build_inner_split.py).  Do not read this file as a
# description of the paper's validation protocol.

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from qmap.benchmark import DBAASPDataset, QMAPBenchmark

SPECIES = "Escherichia coli"
CACHE = Path("cache")
OUT = Path("final_results")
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
    print(f"验证 split {split}...")

    benchmark = (
        QMAPBenchmark(split)
        .with_bacterial_targets([SPECIES])
        .with_canonical_only()
        .with_l_aa_only()
        .with_terminal_modification(False, False)
        .with_length_range(None, 100)
    )

    mask = benchmark.get_train_mask(candidate_sequences)
    X_all = X[candidate_idx[mask]]
    y_all = candidate_y[mask]

    train_idx, val_idx = train_test_split(
        np.arange(len(y_all)),
        test_size=0.2,
        random_state=42
    )

    validation_rows = []

    for k in ks:
        for whiten in [False, True]:
            pca = PCA(
                n_components=k,
                whiten=whiten,
                svd_solver="full"
            )

            X_train = pca.fit_transform(X_all[train_idx])
            X_val = pca.transform(X_all[val_idx])

            for alpha in alphas:
                model = Ridge(alpha=alpha, solver="svd")
                model.fit(X_train, y_all[train_idx])
                pred = model.predict(X_val)

                rmse = np.sqrt(mean_squared_error(y_all[val_idx], pred))

                validation_rows.append({
                    "split": split,
                    "k": k,
                    "whiten": whiten,
                    "alpha": alpha,
                    "val_rmse": rmse
                })

    val_df = pd.DataFrame(validation_rows)
    best = val_df.sort_values("val_rmse").iloc[0].to_dict()

    print("验证集最佳参数:", best)

    # 用完整训练集重新拟合最佳参数
    k = int(best["k"])
    whiten = bool(best["whiten"])
    alpha = float(best["alpha"])

    pca = PCA(
        n_components=k,
        whiten=whiten,
        svd_solver="full"
    )

    X_train_full = pca.fit_transform(X_all)
    y_train_full = y_all

    test_idx = np.array([seq_to_idx[s] for s in benchmark.sequences])
    X_test = pca.transform(X[test_idx])

    model = Ridge(alpha=alpha, solver="svd")
    model.fit(X_train_full, y_train_full)
    pred = model.predict(X_test)

    predictions = [{SPECIES: float(v)} for v in pred]
    metric = benchmark.compute_metrics(predictions)[SPECIES].dict()

    metric.update({
        "split": split,
        "selected_k": k,
        "selected_whiten": whiten,
        "selected_alpha": alpha,
        "validation_rmse": best["val_rmse"]
    })

    rows.append(metric)

results = pd.DataFrame(rows)
results.to_csv(OUT / "validation_selected_test_results.csv", index=False)

print("\n验证集选择后的测试结果:")
print(results)

print("\n平均结果:")
print(results[["rmse", "mae", "r2", "spearman", "kendalls_tau", "pearson"]].mean())
