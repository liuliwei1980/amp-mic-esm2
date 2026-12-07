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
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--species", choices=["EC","SA","PA","KP"], required=True)
parser.add_argument("--split", type=int, choices=range(5), required=True)
args = parser.parse_args()
folders = {"EC":"Linear_experiments", "SA":"SA_experiments",
           "PA":"PA_experiments", "KP":"KP_experiments"}
root = WORK
cache = BASE / folders[args.species] / "cache"
out = root / "controlled_scaling_robust_v1" / args.species / f"split_{args.split}"
assert not out.exists(), "已有输出目录，停止以免覆盖"

seqs = json.loads((cache / "sequences.json").read_text())
emb = np.load(cache / "embeddings.npy", mmap_mode="r")

def load(name):
    df = pd.read_csv(root / "inner_splits" / args.species / f"split_{args.split}" / name)
    idx = df.embedding_row.to_numpy(dtype=int)
    assert [seqs[i] for i in idx] == df.sequence.tolist()
    return emb[idx].astype("float64"), df.log10_mic.to_numpy()

x, y = load("inner_train.csv")
v, z = load("validation.csv")
rows = []
checks = []

with threadpool_limits(limits=4):
    print("开始PCA，仅使用内部训练集和验证集。", flush=True)
    pca = PCA(svd_solver="full").fit(x)
    a, b = pca.transform(x), pca.transform(v)
    floor = pca.explained_variance_[0] * 1e-6
    original_eigenvalues = pca.explained_variance_.copy()
    keep = original_eigenvalues >= floor
    a, b = a[:, keep], b[:, keep]
    retained_eigenvalues = original_eigenvalues[keep]
    w = 1 / np.sqrt(retained_eigenvalues)
    print(
        "保留方向数：", int(keep.sum()),
        "；删除方向数：", int((~keep).sum()),
        flush=True
    )
    top, tail = np.ones(len(w)), np.ones(len(w))
    top[:20], tail[20:] = w[:20], w[20:]
    scales = {"PCA_supported": np.ones(len(w))}
    for k in [5, 10, 20]:
        top = np.ones(len(w))
        tail = np.ones(len(w))
        top[:k] = w[:k]
        tail[k:] = w[k:]
        scales[f"Top{k}"] = top
        scales[f"Tail_after{k}"] = tail
    scales["Full_white"] = w
    mean_pc = a.mean(axis=0)
    a, b = a - mean_pc, b - mean_pc
    energy = np.sum(a*a, axis=0)
    cross = a.T @ (y-y.mean())
    alphas = np.logspace(-6, 6, 25)
    for method, s in scales.items():
        train_scaled = a * s
        val_scaled = b * s
        for alpha in alphas:
            model = Ridge(alpha=float(alpha), solver="lsqr", max_iter=100000, tol=1e-10)
            model.fit(train_scaled, y)
            pred = model.predict(val_scaled)
            assert np.isfinite(pred).all()
            mse = np.mean((z-pred)**2)
            rows.append([
                method, float(alpha), float(np.sqrt(mse)),
                float(1-mse/np.var(z))
            ])
        print("完成：", method, flush=True)

grid = pd.DataFrame(rows, columns=["method", "alpha", "rmse", "r2"])
best = grid.loc[grid.groupby("method").rmse.idxmin()].copy()
best["grid_boundary"] = best.alpha.isin([alphas[0], alphas[-1]])
out.mkdir(parents=True)

scale_table = pd.DataFrame({
    "PC": np.arange(1, len(w)+1),
    "train_eigenvalue": retained_eigenvalues,
    "whitening_scale": w,
})
for method, scale in scales.items():
    scale_table[method] = scale
scale_table.to_csv(out / "scaling_factors.csv", index=False)

grid.to_csv(out / "validation_grid.csv", index=False)
best.to_csv(out / "validation_best.csv", index=False)
pd.DataFrame(checks, columns=["method", "prediction_difference"]).to_csv(
    out / "implementation_checks.csv", index=False)
(out / "config.json").write_text(json.dumps({
    "alpha_grid": alphas.tolist(),
    "eigenvalue_floor_ratio": 1e-6,
    "eigenvalue_floor": float(floor),
    "species": args.species, "split": args.split, "n_original_directions": int(len(original_eigenvalues)),
    "n_retained_directions": int(keep.sum()),
    "retention_rule": "eigenvalue >= largest_eigenvalue * 1e-6",
    "outer_test_used": False}, indent=2))
print("\n验证集选参结果：")
print(best.to_string(index=False))
print("\n全部预测均由sklearn Ridge直接计算。")
print("\n保存位置：", out)
print("这是验证集选参结果，不是独立测试性能。")
