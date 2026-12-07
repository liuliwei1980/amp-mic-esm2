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
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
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
OUT = ROOT / "tuning_v2" / args.species / f"split_{args.split}"
OUT.mkdir(parents=True, exist_ok=True)

sequences = json.loads((CACHE / "sequences.json").read_text())
embeddings = np.load(CACHE / "embeddings.npy", mmap_mode="r")

def load(name):
    table = pd.read_csv(INNER / name)
    idx = table.embedding_row.to_numpy(dtype=int)
    assert [sequences[i] for i in idx] == table.sequence.tolist()
    x = np.asarray(embeddings[idx], dtype=np.float64)
    y = table.log10_mic.to_numpy(dtype=np.float64)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    return x, y

X_train, y_train = load("inner_train.csv")
X_val, y_val = load("validation.csv")

ks = [k for k in [16, 32, 64, 128, 256, 512, 768] if k <= min(X_train.shape[0] - 1, X_train.shape[1])]
alphas = np.logspace(-6, 6, 13).tolist()
rows = []

def evaluate(method, k, a, b):
    models = [("OLS", 0.0)] + [("Ridge", alpha) for alpha in alphas]
    for regressor, alpha in models:
        model = (
            LinearRegression()
            if regressor == "OLS"
            else Ridge(alpha=alpha, solver="svd")
        )
        model.fit(a, y_train)
        pred = model.predict(b)
        assert np.isfinite(pred).all()
        rows.append({
            "species": args.species,
            "split": args.split,
            "method": method,
            "k": k,
            "regressor": regressor,
            "alpha": alpha,
            "validation_rmse": np.sqrt(mean_squared_error(y_val, pred)),
            "validation_r2": r2_score(y_val, pred),
            "validation_pearson": pearsonr(y_val, pred).statistic,
        })
    pd.DataFrame(rows).to_csv(OUT / "validation_grid.csv", index=False)
    print(f"完成：{method}, k={k}", flush=True)

with threadpool_limits(limits=4):
    print("开始搜索；仅使用内部训练/验证集。", flush=True)
    evaluate("Raw", X_train.shape[1], X_train, X_val)

    # 所有候选维度共用一次训练集 PCA 拟合。
    pca = PCA(n_components=max(ks), svd_solver="full")
    train_pc = pca.fit_transform(X_train)
    val_pc = pca.transform(X_val)

    for k in ks:
        a, b = train_pc[:, :k], val_pc[:, :k]
        evaluate("PCA", k, a, b)
        scale = np.sqrt(pca.explained_variance_[:k])
        assert np.all(scale > 0)
        evaluate("PCA_whiten", k, a / scale, b / scale)

results = pd.DataFrame(rows)
# 每种表征/回归器分别根据验证 RMSE 选参数。
best = (
    results.sort_values(
        ["validation_rmse", "k", "alpha"],
        kind="stable"
    )
    .groupby(["method", "regressor"], sort=False)
    .head(1)
    .sort_values(["method", "regressor"])
)
best.to_csv(OUT / "selected_parameters.csv", index=False)

(OUT / "search_config.json").write_text(json.dumps({
    "species": args.species,
    "outer_split": args.split,
    "ks": ks,
    "alphas": alphas,
    "selection_metric": "validation_rmse",
    "test_used": False,
    "note": "PCA_whiten与同子空间同尺度ZCA已通过预测等价性检查"
}, indent=2))

print("\n验证集选出的参数：")
print(best.to_string(index=False))
print("\n结果保存至：", OUT)
print("外层测试集未读取。若最优参数位于网格边界，需检查后再决定是否扩展。")
