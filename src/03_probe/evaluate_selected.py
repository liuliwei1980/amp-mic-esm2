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

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, kendalltau
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from threadpoolctl import threadpool_limits

parser = argparse.ArgumentParser()
parser.add_argument("--species", choices=["EC", "SA", "PA", "KP"], default="EC")
parser.add_argument("--split", type=int, choices=range(5), default=0)
args = parser.parse_args()

ROOT = WORK
folders = {
    "EC": "Linear_experiments",
    "SA": "SA_experiments",
    "PA": "PA_experiments",
    "KP": "KP_experiments",
}
CACHE = BASE / folders[args.species] / "cache"
OUT = ROOT / "test_results" / args.species / f"split_{args.split}"
OUT.mkdir(parents=True, exist_ok=True)
assert not (OUT / "metrics.csv").exists(), "已有测试结果，停止以免覆盖"

parameter_file = (
    ROOT / "tuning_v2" / args.species
    / f"split_{args.split}" / "selected_parameters.csv"
)
selected = pd.read_csv(parameter_file)
expected = {
    (m, r)
    for m in ["Raw", "PCA", "PCA_whiten"]
    for r in ["OLS", "Ridge"]
}
assert len(selected) == 6
assert set(zip(selected.method, selected.regressor)) == expected
assert selected.species.eq(args.species).all()
assert selected["split"].eq(args.split).all()

sequences = json.loads((CACHE / "sequences.json").read_text())
embeddings = np.load(CACHE / "embeddings.npy", mmap_mode="r")

def load(part):
    path = ROOT / "splits" / args.species / f"split_{args.split}_{part}.csv"
    df = pd.read_csv(path)
    idx = df.embedding_row.to_numpy(dtype=int)
    assert [sequences[i] for i in idx] == df.sequence.tolist()
    x = np.asarray(embeddings[idx], dtype=np.float64)
    y = df.log10_mic.to_numpy(dtype=np.float64)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert np.allclose(y, np.log10(df.mic_uM.to_numpy()))
    return df, x, y

train, X_train, y_train = load("train")
test, X_test, y_test = load("test")
assert not (set(train.sequence) & set(test.sequence))

selected.to_csv(OUT / "frozen_parameters.csv", index=False)
(OUT / "parameter_source.json").write_text(json.dumps({
    "path": str(parameter_file),
    "sha256": hashlib.sha256(parameter_file.read_bytes()).hexdigest(),
    "selection": "internal homology-separated validation RMSE",
    "test_used_for_selection": False,
}, indent=2))

rows, checks = [], []
predictions = test[["sample_id", "sequence", "log10_mic"]].copy()
pca_cache = {}

def fit_predict(a, b, regressor, alpha):
    model = (
        LinearRegression()
        if regressor == "OLS"
        else Ridge(alpha=alpha, solver="svd")
    )
    model.fit(a, y_train)
    return model.predict(b)

def record(method, regressor, k, alpha, pred):
    assert np.isfinite(pred).all()
    rows.append({
        "species": args.species,
        "split": args.split,
        "method": method,
        "regressor": regressor,
        "k": k,
        "alpha": alpha,
        "n_train": len(train),
        "n_test": len(test),
        "rmse": np.sqrt(mean_squared_error(y_test, pred)),
        "mae": mean_absolute_error(y_test, pred),
        "r2": r2_score(y_test, pred),
        "pearson": pearsonr(y_test, pred).statistic,
        "spearman": spearmanr(y_test, pred).statistic,
        "kendalls_tau": kendalltau(y_test, pred).statistic,
    })
    predictions[f"{method}_{regressor}"] = pred

with threadpool_limits(limits=4):
    for row in selected.itertuples(index=False):
        method, regressor = row.method, row.regressor
        k, alpha = int(row.k), float(row.alpha)
        print(f"运行 {args.species} split {args.split}: "
              f"{method} + {regressor}, k={k}, alpha={alpha}", flush=True)

        if method == "Raw":
            a, b = X_train, X_test
        else:
            if k not in pca_cache:
                pca = PCA(n_components=k, svd_solver="full")
                a_pc = pca.fit_transform(X_train)
                b_pc = pca.transform(X_test)
                pca_cache[k] = (pca, a_pc, b_pc)

            pca, a_pc, b_pc = pca_cache[k]
            if method == "PCA":
                a, b = a_pc, b_pc
            else:
                scale = np.sqrt(pca.explained_variance_)
                assert np.all(scale > 0)
                a, b = a_pc / scale, b_pc / scale

        pred = fit_predict(a, b, regressor, alpha)
        record(method, regressor, k, alpha, pred)

        if method == "PCA_whiten":
            # 同一保留子空间、同一白化尺度的截断 ZCA。
            a_zca = a @ pca.components_
            b_zca = b @ pca.components_
            pred_zca = fit_predict(a_zca, b_zca, regressor, alpha)
            record("ZCA_truncated", regressor, k, alpha, pred_zca)
            checks.append({
                "regressor": regressor,
                "k": k,
                "alpha": alpha,
                "max_abs_prediction_difference": float(
                    np.max(np.abs(pred - pred_zca))
                ),
                "allclose": bool(np.allclose(
                    pred, pred_zca, rtol=1e-8, atol=1e-8
                )),
            })

metrics = pd.DataFrame(rows)
metrics.to_csv(OUT / "metrics.csv", index=False)
predictions.to_csv(OUT / "predictions.csv", index=False)
pd.DataFrame(checks).to_csv(OUT / "zca_equivalence.csv", index=False)

print("\n外层测试结果：")
print(metrics[["method", "regressor", "k", "alpha",
               "rmse", "r2", "pearson"]].to_string(index=False))
print("\nPCA白化与截断ZCA的等价性检查：")
print(pd.DataFrame(checks).to_string(index=False))
print("\n保存位置：", OUT)
