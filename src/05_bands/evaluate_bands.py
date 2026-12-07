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
from scipy.stats import pearsonr, spearmanr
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
OUT = ROOT / "band_test_results" / args.species / f"split_{args.split}"
OUT.mkdir(parents=True, exist_ok=True)
assert not (OUT / "metrics.csv").exists(), "已有结果，停止以免覆盖"

source = (
    ROOT / "band_prediction" / args.species
    / f"split_{args.split}" / "validation_best.csv"
)
selected = pd.read_csv(source)
bands = {
    "PC_1_16": (0, 16),
    "PC_17_64": (16, 64),
    "PC_65_256": (64, 256),
    "PC_1_256": (0, 256),
}
assert len(selected) == 8
assert set(zip(selected.band, selected.regressor)) == {
    (band, regressor)
    for band in bands
    for regressor in ["OLS", "Ridge"]
}

seqs = json.loads((CACHE / "sequences.json").read_text())
emb = np.load(CACHE / "embeddings.npy", mmap_mode="r")

def load(part):
    table = pd.read_csv(
        ROOT / "splits" / args.species
        / f"split_{args.split}_{part}.csv"
    )
    idx = table.embedding_row.to_numpy(dtype=int)
    assert [seqs[i] for i in idx] == table.sequence.tolist()
    x = np.asarray(emb[idx], dtype=np.float64)
    y = table.log10_mic.to_numpy(dtype=np.float64)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    return table, x, y

train, X_train, y_train = load("train")
test, X_test, y_test = load("test")
assert not (set(train.sequence) & set(test.sequence))

selected.to_csv(OUT / "frozen_parameters.csv", index=False)
(OUT / "provenance.json").write_text(json.dumps({
    "parameter_source": str(source),
    "parameter_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "analysis": "Exploratory band analysis designed after main test evaluation",
    "alpha_selection": "Internal validation only",
}, indent=2))

predictions = test[["sample_id", "sequence", "log10_mic"]].copy()
rows = []

def record(band, regressor, alpha, dimension, pred):
    assert np.isfinite(pred).all()
    predictions[f"{band}_{regressor}"] = pred
    rows.append({
        "species": args.species,
        "split": args.split,
        "band": band,
        "n_components": dimension,
        "regressor": regressor,
        "alpha": alpha,
        "n_train": len(train),
        "n_test": len(test),
        "rmse": np.sqrt(mean_squared_error(y_test, pred)),
        "mae": mean_absolute_error(y_test, pred),
        "r2": r2_score(y_test, pred),
        "pearson": (
            float(pearsonr(y_test, pred).statistic)
            if np.std(pred) > 0 else np.nan
        ),
        "spearman": (
            float(spearmanr(y_test, pred).statistic)
            if np.std(pred) > 0 else np.nan
        ),
    })

with threadpool_limits(limits=4):
    # 重新在完整外层训练集拟合；测试集只应用变换。
    pca = PCA(n_components=256, svd_solver="full")
    a = pca.fit_transform(X_train)
    b = pca.transform(X_test)

    for row in selected.itertuples(index=False):
        start, stop = bands[row.band]
        alpha = float(row.alpha)
        model = (
            LinearRegression()
            if row.regressor == "OLS"
            else Ridge(alpha=alpha, solver="svd")
        )
        model.fit(a[:, start:stop], y_train)
        pred = model.predict(b[:, start:stop])
        record(row.band, row.regressor, alpha, stop-start, pred)
        print(f"完成 {args.species} split {args.split}: "
              f"{row.band} + {row.regressor}", flush=True)

record(
    "Train_mean", "Baseline", 0.0, 0,
    np.full(len(y_test), y_train.mean())
)

metrics = pd.DataFrame(rows)
metrics.to_csv(OUT / "metrics.csv", index=False)
predictions.to_csv(OUT / "predictions.csv", index=False)

print("\n分段外层测试结果：")
print(metrics[["band", "regressor", "alpha", "rmse", "r2", "pearson"]]
      .to_string(index=False))
print("\n保存位置：", OUT)
