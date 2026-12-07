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
CACHE = (BASE / "Linear_experiments" / "cache")
INNER = ROOT / "inner_splits/EC/split_0"
OUT = ROOT / "checks/EC_split_0"
OUT.mkdir(parents=True, exist_ok=True)

sequences = json.loads((CACHE / "sequences.json").read_text())
embeddings = np.load(CACHE / "embeddings.npy")
train = pd.read_csv(INNER / "inner_train.csv")
val = pd.read_csv(INNER / "validation.csv")

def load_features(table):
    idx = table["embedding_row"].to_numpy(dtype=int)
    assert [sequences[i] for i in idx] == table["sequence"].tolist()
    x = embeddings[idx].astype(np.float64)
    assert np.isfinite(x).all()
    return x

X_train = load_features(train)
X_val = load_features(val)
y_train = train["log10_mic"].to_numpy()
y_val = val["log10_mic"].to_numpy()

print("开始检查：只使用内部训练集和验证集。", flush=True)

with threadpool_limits(limits=4):
    # 只在内部训练集拟合 PCA。
    pca = PCA(n_components=64, svd_solver="full")
    train_pc = pca.fit_transform(X_train)
    val_pc = pca.transform(X_val)

    # 同一保留子空间内，白化后再旋转回原始坐标。
    eigenvalues = pca.explained_variance_
    assert np.all(eigenvalues > 0)
    scale = np.sqrt(eigenvalues)
    train_white = train_pc / scale
    val_white = val_pc / scale
    train_zca = train_white @ pca.components_
    val_zca = val_white @ pca.components_

    branches = {
        "Raw": (X_train, X_val),
        "PCA_64": (train_pc, val_pc),
        "PCA_whiten_64": (train_white, val_white),
        "ZCA_truncated_64": (train_zca, val_zca),
    }

    rows, predictions = [], {}
    for method, (a, b) in branches.items():
        for regressor in ["OLS", "Ridge"]:
            print(f"运行 {method} + {regressor}", flush=True)
            model = (
                LinearRegression()
                if regressor == "OLS"
                else Ridge(alpha=1.0, solver="svd")
            )
            model.fit(a, y_train)
            pred = model.predict(b)
            assert np.isfinite(pred).all()
            predictions[(method, regressor)] = pred
            rows.append({
                "method": method,
                "regressor": regressor,
                "rmse": np.sqrt(mean_squared_error(y_val, pred)),
                "r2": r2_score(y_val, pred),
                "pearson": pearsonr(y_val, pred).statistic,
            })

    checks = []
    for regressor in ["OLS", "Ridge"]:
        a = predictions[("PCA_whiten_64", regressor)]
        b = predictions[("ZCA_truncated_64", regressor)]
        checks.append({
            "comparison": "PCA_whiten_vs_ZCA",
            "regressor": regressor,
            "max_abs_prediction_difference": np.max(np.abs(a - b)),
        })

    checks.append({
        "comparison": "PCA_vs_PCA_whiten",
        "regressor": "OLS",
        "max_abs_prediction_difference": np.max(np.abs(
            predictions[("PCA_64", "OLS")]
            - predictions[("PCA_whiten_64", "OLS")]
        )),
    })

results = pd.DataFrame(rows)
checks = pd.DataFrame(checks)
results.to_csv(OUT / "validation_metrics.csv", index=False)
checks.to_csv(OUT / "prediction_equivalence.csv", index=False)

prediction_table = val[["sample_id", "sequence", "log10_mic"]].copy()
for (method, regressor), pred in predictions.items():
    prediction_table[f"{method}_{regressor}"] = pred
prediction_table.to_csv(OUT / "validation_predictions.csv", index=False)

print("\n内部验证结果：")
print(results.to_string(index=False))
print("\n预测等价性检查：")
print(checks.to_string(index=False))
print("\n保存位置：", OUT)
print("本次未进行超参数搜索，也未评价外层测试集。")
