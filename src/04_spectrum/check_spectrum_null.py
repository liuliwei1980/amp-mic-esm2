# --- path bootstrap (public release; see config/paths.py) ---
import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = Path(os.environ.get("AMP_MIC_BASE", _REPO_ROOT)).resolve()
WORK = Path(os.environ.get("AMP_MIC_WORK", BASE / "AMP_MIC_ESM2_final")).resolve()
# --- end path bootstrap ---

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

ROOT = WORK
CACHE = (BASE / "Linear_experiments" / "cache")
INNER = ROOT / "inner_splits/EC/split_0"
OUT = ROOT / "spectrum_null/EC/split_0"
OUT.mkdir(parents=True, exist_ok=True)

seqs = json.loads((CACHE / "sequences.json").read_text())
emb = np.load(CACHE / "embeddings.npy", mmap_mode="r")

def load(name):
    df = pd.read_csv(INNER / name)
    idx = df.embedding_row.to_numpy(dtype=int)
    assert [seqs[i] for i in idx] == df.sequence.tolist()
    return np.asarray(emb[idx], dtype=np.float64), df.log10_mic.to_numpy()

X_train, _ = load("inner_train.csv")
X_val, y = load("validation.csv")

print("开始计算PCA和199次标签置换参照……", flush=True)
with threadpool_limits(limits=4):
    pca = PCA(n_components=min(X_train.shape), svd_solver="full")
    pca.fit(X_train)
    scores = pca.transform(X_val)

    tol = (
        np.finfo(float).eps * max(X_train.shape)
        * pca.singular_values_[0]
    )
    valid = pca.singular_values_ > tol

    scores -= scores.mean(axis=0)
    norms = np.linalg.norm(scores, axis=0)
    valid &= norms > 0
    normalized = np.zeros_like(scores)
    normalized[:, valid] = scores[:, valid] / norms[valid]

    yc = y - y.mean()
    yc /= np.linalg.norm(yc)
    observed = (normalized.T @ yc) ** 2

    rng = np.random.default_rng(2026)
    null_labels = np.column_stack([
        rng.permutation(yc) for _ in range(199)
    ])
    null_r2 = (normalized.T @ null_labels) ** 2

rows = []
pc = np.arange(1, scores.shape[1] + 1)
for name, start, stop in [
    ("PC_1_16", 1, 16),
    ("PC_17_64", 17, 64),
    ("PC_65_256", 65, 256),
    ("PC_257_end", 257, len(pc)),
]:
    mask = valid & (pc >= start) & (pc <= stop)
    if not mask.any():
        continue
    reference = null_r2[mask].mean(axis=0)
    rows.append({
        "band": name,
        "n_components": int(mask.sum()),
        "observed_mean_r_squared": float(observed[mask].mean()),
        "null_mean": float(reference.mean()),
        "null_95pct": float(np.quantile(reference, 0.95)),
        "observed_minus_null_mean": float(
            observed[mask].mean() - reference.mean()
        ),
    })

result = pd.DataFrame(rows)
result.to_csv(OUT / "exploratory_null_reference.csv", index=False)
np.savez_compressed(
    OUT / "null_reference.npz",
    observed_r_squared=observed,
    null_r_squared=null_r2,
    valid=valid,
)
print(result.to_string(index=False))
print("\n保存位置：", OUT)
print("这是逐样本置换的探索性参照，不是同源结构校正后的显著性检验。")
