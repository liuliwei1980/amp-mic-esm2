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
from sklearn.decomposition import PCA
from qmap.benchmark import DBAASPDataset, QMAPBenchmark

SPECIES = "Escherichia coli"
ROOT = Path(".")
CACHE = ROOT / "cache"
OUT = ROOT / "outputs"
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

all_results = []

for split in range(5):
    print(f"分析 split {split}...")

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

    print("训练样本数:", X_train.shape[0])
    print("特征维度:", X_train.shape[1])

    # PCA只在当前划分的训练数据上拟合
    pca = PCA(
        n_components=min(X_train.shape[0], X_train.shape[1]),
        svd_solver="full"
    )
    pca.fit(X_train)

    eigenvalues = pca.explained_variance_
    variance_ratio = pca.explained_variance_ratio_
    cumulative_ratio = np.cumsum(variance_ratio)

    p = eigenvalues / eigenvalues.sum()
    p = p[p > 0]
    effective_rank = np.exp(-(p * np.log(p)).sum())

    def first_k(target):
        ids = np.where(cumulative_ratio >= target)[0]
        return int(ids[0] + 1) if len(ids) else len(cumulative_ratio)

    result = {
        "split": split,
        "n_train": X_train.shape[0],
        "n_features": X_train.shape[1],
        "effective_rank": effective_rank,
        "pc_for_90pct": first_k(0.90),
        "pc_for_95pct": first_k(0.95),
        "pc_for_99pct": first_k(0.99),
        "largest_eigenvalue": eigenvalues[0],
        "smallest_eigenvalue": eigenvalues[-1],
        "condition_number": eigenvalues[0] / max(eigenvalues[-1], 1e-30),
    }

    all_results.append(result)

    np.savez(
        OUT / f"spectrum_split_{split}.npz",
        eigenvalues=eigenvalues,
        variance_ratio=variance_ratio,
        cumulative_ratio=cumulative_ratio,
    )

summary = OUT / "spectrum_summary.json"
summary.write_text(json.dumps(all_results, indent=2))

print("\n谱分析完成。")
print(summary)
for r in all_results:
    print(r)
