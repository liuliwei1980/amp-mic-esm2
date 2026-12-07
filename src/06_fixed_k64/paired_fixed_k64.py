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
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr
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
OUT = ROOT / "paired_analysis" / args.species / f"split_{args.split}"
OUT.mkdir(parents=True, exist_ok=True)
assert not (OUT / "metrics.csv").exists(), "已有结果，停止以免覆盖"

k = 64
grid_path = ROOT / "tuning_v2" / args.species / f"split_{args.split}" / "validation_grid.csv"
grid = pd.read_csv(grid_path)

# 只根据已有内部验证结果，分别选择两组在k=64时的alpha。
selected = []
for method in ["PCA", "PCA_whiten"]:
    candidates = grid[
        (grid.method == method)
        & (grid.regressor == "Ridge")
        & (grid.k == k)
    ]
    assert len(candidates) > 0
    best = candidates.sort_values(
        ["validation_rmse", "alpha"], kind="stable"
    ).iloc[0]
    selected.append(best)

selected = pd.DataFrame(selected)
selected.to_csv(OUT / "selected_from_validation.csv", index=False)
print("固定k=64，验证集选出的Ridge参数：", flush=True)
print(selected[["method", "alpha", "validation_rmse"]].to_string(index=False))

seqs = json.loads((CACHE / "sequences.json").read_text())
embeddings = np.load(CACHE / "embeddings.npy", mmap_mode="r")

def load(part):
    table = pd.read_csv(ROOT / "splits" / args.species / f"split_{args.split}_{part}.csv")
    idx = table.embedding_row.to_numpy(dtype=int)
    assert [seqs[i] for i in idx] == table.sequence.tolist()
    x = np.asarray(embeddings[idx], dtype=np.float64)
    y = table.log10_mic.to_numpy(dtype=np.float64)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    return table, x, y

train, X_train, y_train = load("train")
test, X_test, y_test = load("test")
assert not (set(train.sequence) & set(test.sequence))

rows = []
predictions = test[["sample_id", "sequence", "log10_mic"]].copy()

with threadpool_limits(limits=4):
    pca = PCA(n_components=k, svd_solver="full")
    a = pca.fit_transform(X_train)
    b = pca.transform(X_test)
    scale = np.sqrt(pca.explained_variance_)
    assert np.all(scale > 0)

    branches = {
        "PCA": (a, b),
        "PCA_whiten": (a / scale, b / scale),
    }

    for method, (x_train, x_test) in branches.items():
        alpha = float(
            selected.loc[selected.method == method, "alpha"].iloc[0]
        )
        for regressor in ["OLS", "Ridge"]:
            model = (
                LinearRegression()
                if regressor == "OLS"
                else Ridge(alpha=alpha, solver="svd")
            )
            model.fit(x_train, y_train)
            pred = model.predict(x_test)
            assert np.isfinite(pred).all()
            predictions[f"{method}_{regressor}"] = pred
            rows.append({
                "species": args.species,
                "split": args.split,
                "k": k,
                "method": method,
                "regressor": regressor,
                "alpha": 0.0 if regressor == "OLS" else alpha,
                "rmse": np.sqrt(mean_squared_error(y_test, pred)),
                "r2": r2_score(y_test, pred),
                "pearson": pearsonr(y_test, pred).statistic,
            })

metrics = pd.DataFrame(rows)
metrics.to_csv(OUT / "metrics.csv", index=False)
predictions.to_csv(OUT / "predictions.csv", index=False)

delta_rows = []
for regressor in ["OLS", "Ridge"]:
    raw = metrics[
        (metrics.method == "PCA") & (metrics.regressor == regressor)
    ].iloc[0]
    white = metrics[
        (metrics.method == "PCA_whiten") & (metrics.regressor == regressor)
    ].iloc[0]
    delta_rows.append({
        "regressor": regressor,
        "delta_rmse_whiten_minus_pca": white.rmse - raw.rmse,
        "delta_r2_whiten_minus_pca": white.r2 - raw.r2,
        "delta_pearson_whiten_minus_pca": white.pearson - raw.pearson,
        "max_abs_prediction_difference": float(np.max(np.abs(
            predictions[f"PCA_whiten_{regressor}"]
            - predictions[f"PCA_{regressor}"]
        ))),
    })

deltas = pd.DataFrame(delta_rows)
deltas.to_csv(OUT / "paired_deltas.csv", index=False)

print("\n同维度外层测试结果：")
print(metrics.to_string(index=False))
print("\n配对差值（白化减去不白化）：")
print(deltas.to_string(index=False))
print("\n保存位置：", OUT)
print("这是查看主实验后的补充分析；k固定为64，未根据测试表现选alpha。")
