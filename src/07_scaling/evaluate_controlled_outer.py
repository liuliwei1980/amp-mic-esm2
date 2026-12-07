# --- path bootstrap (public release; see config/paths.py) ---
import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = Path(os.environ.get("AMP_MIC_BASE", _REPO_ROOT)).resolve()
WORK = Path(os.environ.get("AMP_MIC_WORK", BASE / "AMP_MIC_ESM2_final")).resolve()
# --- end path bootstrap ---

from pathlib import Path
import argparse
import hashlib
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from threadpoolctl import threadpool_limits

parser = argparse.ArgumentParser()
parser.add_argument("--species", choices=["EC", "SA", "PA", "KP"], required=True)
parser.add_argument("--split", type=int, choices=range(5), required=True)
args = parser.parse_args()

ROOT = WORK
FROZEN = ROOT / "frozen_controlled_scaling_20261024_150106"
OUT = ROOT / "controlled_outer_v1" / args.species / f"split_{args.split}"
assert not OUT.exists(), f"输出目录已存在，停止以免覆盖：{OUT}"

# 核实冻结文件没有发生变化。
manifest = json.loads((FROZEN / "freeze_manifest.json").read_text())
for name, expected_hash in manifest["sha256"].items():
    actual = hashlib.sha256((FROZEN / name).read_bytes()).hexdigest()
    assert actual == expected_hash, f"冻结文件校验失败：{name}"

parameter_folder = (
    FROZEN / "controlled_scaling_robust_v1"
    / args.species / f"split_{args.split}"
)
selected_path = parameter_folder / "validation_best.csv"
selected = pd.read_csv(selected_path)
config = json.loads((parameter_folder / "config.json").read_text())
floor_ratio = float(config["eigenvalue_floor_ratio"])

expected_methods = {
    "PCA_supported", "Top5", "Top10", "Top20",
    "Tail_after5", "Tail_after10", "Tail_after20", "Full_white"
}
assert len(selected) == 8
assert set(selected.method) == expected_methods

folders = {
    "EC": "Linear_experiments",
    "SA": "SA_experiments",
    "PA": "PA_experiments",
    "KP": "KP_experiments",
}
cache = ROOT.parent / folders[args.species] / "cache"
sequences = json.loads((cache / "sequences.json").read_text())
embeddings = np.load(cache / "embeddings.npy", mmap_mode="r")

def load(part):
    path = (
        ROOT / "splits" / args.species
        / f"split_{args.split}_{part}.csv"
    )
    table = pd.read_csv(path)
    idx = table.embedding_row.to_numpy(dtype=int)
    assert [sequences[i] for i in idx] == table.sequence.tolist()
    x = np.asarray(embeddings[idx], dtype=np.float64)
    y = table.log10_mic.to_numpy(dtype=np.float64)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    return table, x, y

train, x, y = load("train")
test, v, z = load("test")
assert not set(train.sequence) & set(test.sequence)

predictions = test[["sample_id", "sequence", "log10_mic"]].copy()
rows = []

print("开始外层评估：仅使用冻结参数，不根据测试结果选参。", flush=True)

with threadpool_limits(limits=4):
    pca = PCA(svd_solver="full").fit(x)
    a, b = pca.transform(x), pca.transform(v)
    eigenvalues = pca.explained_variance_
    floor = eigenvalues[0] * floor_ratio
    keep = eigenvalues >= floor
    a, b = a[:, keep], b[:, keep]
    retained = eigenvalues[keep]
    w = 1 / np.sqrt(retained)

    # 与内部实验一致，仅用训练坐标均值中心化。
    mean_pc = a.mean(axis=0)
    a, b = a - mean_pc, b - mean_pc

    scales = {"PCA_supported": np.ones(len(w))}
    for k in [5, 10, 20]:
        top, tail = np.ones(len(w)), np.ones(len(w))
        top[:k] = w[:k]
        tail[k:] = w[k:]
        scales[f"Top{k}"] = top
        scales[f"Tail_after{k}"] = tail
    scales["Full_white"] = w

    print(
        f"外层训练={len(y)}，测试={len(z)}，保留方向={len(w)}",
        flush=True
    )

    for row in selected.itertuples(index=False):
        scale = scales[row.method]
        model = Ridge(
            alpha=float(row.alpha),
            solver="lsqr",
            max_iter=100000,
            tol=1e-10
        )
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            model.fit(a * scale, y)
            pred = model.predict(b * scale)

        assert np.isfinite(pred).all()
        n_iter = int(np.asarray(model.n_iter_).max())
        assert n_iter < 100000, "达到迭代上限，停止并检查"

        predictions[row.method] = pred
        rows.append({
            "species": args.species,
            "split": args.split,
            "method": row.method,
            "alpha": float(row.alpha),
            "validation_grid_boundary": bool(row.grid_boundary),
            "n_train": len(y),
            "n_test": len(z),
            "n_retained": len(w),
            "rmse": float(np.sqrt(mean_squared_error(z, pred))),
            "r2": float(r2_score(z, pred)),
            "pearson": (
                float(np.corrcoef(z, pred)[0, 1])
                if np.ptp(pred) > 0 else np.nan
            ),
            "n_iter": n_iter,
            "warnings": " | ".join(str(item.message) for item in captured),
        })
        print(f"完成：{row.method}，alpha={row.alpha:g}", flush=True)

metrics = pd.DataFrame(rows)
baseline = metrics.loc[metrics.method == "PCA_supported"].iloc[0]
metrics["delta_r2_vs_supported"] = metrics.r2 - baseline.r2
metrics["delta_rmse_vs_supported"] = metrics.rmse - baseline.rmse

# 所有分支成功后才保存。
OUT.mkdir(parents=True)
metrics.to_csv(OUT / "metrics.csv", index=False)
predictions.to_csv(OUT / "predictions.csv", index=False)
selected.to_csv(OUT / "frozen_parameters.csv", index=False)

scale_table = pd.DataFrame({
    "PC": np.arange(1, len(w) + 1),
    "train_eigenvalue": retained,
})
for method, scale in scales.items():
    scale_table[method] = scale
scale_table.to_csv(OUT / "scaling_factors.csv", index=False)

(OUT / "provenance.json").write_text(json.dumps({
    "frozen_directory": str(FROZEN),
    "parameter_sha256": hashlib.sha256(selected_path.read_bytes()).hexdigest(),
    "evaluation_script_sha256": hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest(),
    "alpha_selected_on": "corresponding internal validation only",
    "refit_on": "complete corresponding outer training CSV",
    "pca_and_scaling_fit_on": "outer training only",
    "retention_rule": "eigenvalue >= largest_eigenvalue * floor_ratio",
    "floor_ratio": floor_ratio,
    "eigenvalue_floor": float(floor),
    "n_retained": int(len(w)),
    "solver": "lsqr",
    "max_iter": 100000,
    "tol": 1e-10,
    "analysis_type": "exploratory controlled scaling outer evaluation",
}, indent=2))

print("\n外层测试结果：")
print(metrics[[
    "method", "alpha", "rmse", "r2", "delta_r2_vs_supported"
]].to_string(index=False))
print("\n保存位置：", OUT)
print("本次未根据外层测试表现调整参数。")
