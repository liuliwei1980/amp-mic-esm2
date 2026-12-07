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
OUT = ROOT / "band_prediction" / args.species / f"split_{args.split}"
OUT.mkdir(parents=True, exist_ok=True)

seqs = json.loads((CACHE / "sequences.json").read_text())
emb = np.load(CACHE / "embeddings.npy", mmap_mode="r")

def load(name):
    df = pd.read_csv(INNER / name)
    idx = df.embedding_row.to_numpy(dtype=int)
    assert [seqs[i] for i in idx] == df.sequence.tolist()
    return (
        np.asarray(emb[idx], dtype=np.float64),
        df.log10_mic.to_numpy(dtype=np.float64),
    )

X_train, y_train = load("inner_train.csv")
X_val, y_val = load("validation.csv")
alphas = np.logspace(-6, 6, 13)
rows = []

with threadpool_limits(limits=4):
    pca = PCA(n_components=256, svd_solver="full")
    a = pca.fit_transform(X_train)
    b = pca.transform(X_val)

    bands = {
        "PC_1_16": (0, 16),
        "PC_17_64": (16, 64),
        "PC_65_256": (64, 256),
        "PC_1_256": (0, 256),
    }

    for band, (start, stop) in bands.items():
        print(f"运行 {band}", flush=True)
        configurations = [("OLS", 0.0)] + [
            ("Ridge", float(alpha)) for alpha in alphas
        ]

        for regressor, alpha in configurations:
            model = (
                LinearRegression()
                if regressor == "OLS"
                else Ridge(alpha=alpha, solver="svd")
            )
            model.fit(a[:, start:stop], y_train)
            pred = model.predict(b[:, start:stop])
            assert np.isfinite(pred).all()
            rows.append({
                "band": band,
                "n_components": stop - start,
                "regressor": regressor,
                "alpha": alpha,
                "validation_rmse": np.sqrt(
                    mean_squared_error(y_val, pred)
                ),
                "validation_r2": r2_score(y_val, pred),
                "validation_pearson": pearsonr(y_val, pred).statistic,
            })

results = pd.DataFrame(rows)
results.to_csv(OUT / "validation_grid.csv", index=False)

best = (
    results.sort_values(["validation_rmse", "alpha"], kind="stable")
    .groupby(["band", "regressor"], sort=False)
    .head(1)
    .sort_values(["band", "regressor"])
)
best.to_csv(OUT / "validation_best.csv", index=False)

baseline = np.full(len(y_val), y_train.mean())
print("\n训练均值基线的验证RMSE：",
      np.sqrt(mean_squared_error(y_val, baseline)))
print("\n分段联合预测结果：")
print(best.to_string(index=False))
print("\n保存位置：", OUT)
print("这些是用于选alpha的验证结果，不是独立测试性能。")
