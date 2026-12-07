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
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--species", choices=["EC", "SA", "PA", "KP"], default="EC")
parser.add_argument("--split", type=int, choices=range(5), default=0)
args = parser.parse_args()

folders = {
    "EC": "Linear_experiments",
    "SA": "SA_experiments",
    "PA": "PA_experiments",
    "KP": "KP_experiments",
}
CACHE = BASE / folders[args.species] / "cache"
INNER = ROOT / "inner_splits" / args.species / f"split_{args.split}"
OUT = ROOT / "information_spectrum" / args.species / f"split_{args.split}"
OUT.mkdir(parents=True, exist_ok=True)

sequences = json.loads((CACHE / "sequences.json").read_text())
embeddings = np.load(CACHE / "embeddings.npy", mmap_mode="r")

def load(name):
    df = pd.read_csv(INNER / name)
    idx = df.embedding_row.to_numpy(dtype=int)
    assert [sequences[i] for i in idx] == df.sequence.tolist()
    x = np.asarray(embeddings[idx], dtype=np.float64)
    y = df.log10_mic.to_numpy(dtype=np.float64)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    return x, y

X_train, y_train = load("inner_train.csv")
X_val, y_val = load("validation.csv")

def correlations(x, y):
    xc = x - x.mean(axis=0)
    yc = y - y.mean()
    denominator = np.linalg.norm(xc, axis=0) * np.linalg.norm(yc)
    return np.divide(
        xc.T @ yc, denominator,
        out=np.full(x.shape[1], np.nan),
        where=denominator > 0,
    )

print("开始：仅使用内部训练集和验证集。", flush=True)

with threadpool_limits(limits=4):
    pca = PCA(
        n_components=min(X_train.shape),
        svd_solver="full",
    )
    train_pc = pca.fit_transform(X_train)
    val_pc = pca.transform(X_val)

    train_r = correlations(train_pc, y_train)
    val_r = correlations(val_pc, y_val)

# 按奇异值相对阈值标注数值有效方向，不解释近零方向的相关性。
tolerance = (
    np.finfo(np.float64).eps
    * max(X_train.shape)
    * pca.singular_values_[0]
)
valid = pca.singular_values_ > tolerance

table = pd.DataFrame({
    "pc": np.arange(1, len(train_r) + 1),
    "eigenvalue": pca.explained_variance_,
    "variance_ratio": pca.explained_variance_ratio_,
    "cumulative_variance": np.cumsum(pca.explained_variance_ratio_),
    "numerically_valid": valid,
    "train_pearson": np.where(valid, train_r, np.nan),
    "validation_pearson": np.where(valid, val_r, np.nan),
    "train_r_squared": np.where(valid, train_r**2, np.nan),
    "validation_r_squared": np.where(valid, val_r**2, np.nan),
})
table.to_csv(OUT / "pc_information_spectrum.csv", index=False)

eigenvalues = pca.explained_variance_[valid]
weights = eigenvalues / eigenvalues.sum()
summary = {
    "species": args.species,
    "outer_split": args.split,
    "n_inner_train": len(y_train),
    "n_validation": len(y_val),
    "numerical_rank": int(valid.sum()),
    "effective_rank": float(np.exp(-np.sum(weights * np.log(weights)))),
    "pc_for_90pct": int(np.searchsorted(
        table.cumulative_variance.to_numpy(), 0.90
    ) + 1),
    "pc_for_95pct": int(np.searchsorted(
        table.cumulative_variance.to_numpy(), 0.95
    ) + 1),
    "singular_value_tolerance": float(tolerance),
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))

bands = []
for name, start, stop in [
    ("PC_1_16", 1, 16),
    ("PC_17_64", 17, 64),
    ("PC_65_256", 65, 256),
    ("PC_257_end", 257, len(table)),
]:
    sub = table[
        table.pc.between(start, stop) & table.numerically_valid
    ]
    if len(sub):
        bands.append({
            "band": name,
            "n_components": len(sub),
            "variance_share": sub.variance_ratio.sum(),
            "mean_train_r_squared": sub.train_r_squared.mean(),
            "mean_validation_r_squared": sub.validation_r_squared.mean(),
            "same_correlation_sign_fraction": np.mean(
                np.sign(sub.train_pearson)
                == np.sign(sub.validation_pearson)
            ),
        })

bands = pd.DataFrame(bands)
bands.to_csv(OUT / "band_summary.csv", index=False)

print("\n谱统计：")
print(json.dumps(summary, indent=2))
print("\n分段描述：")
print(bands.to_string(index=False))
print("\n保存位置：", OUT)
print("注意：相关系数平方不是互信息，也不是因果贡献。")
