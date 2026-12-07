# --- path bootstrap (public release; see config/paths.py) ---
import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = Path(os.environ.get("AMP_MIC_BASE", _REPO_ROOT)).resolve()
WORK = Path(os.environ.get("AMP_MIC_WORK", BASE / "AMP_MIC_ESM2_final")).resolve()
# --- end path bootstrap ---

import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from scipy.stats import spearmanr

ROOT = WORK
ALPHAS = np.logspace(-6, 6, 25)
AA = "ACDEFGHIKLMNPQRSTVWY"
HYDRO = set("AILMFWVY")
AROM = set("FWY")
POS = set("KR")
NEG = set("DE")
POLAR = set("STNQ")

def make_feature(seq, method):
    seq = str(seq).upper()
    n = max(len(seq), 1)
    comp = np.array([seq.count(a) / n for a in AA], dtype=float)

    if method == "AA":
        return comp

    if method == "AA_length":
        return np.r_[comp, len(seq)]

    charge = (sum(a in POS for a in seq)
              - sum(a in NEG for a in seq)) / n
    hydrophobic = sum(a in HYDRO for a in seq) / n
    aromatic = sum(a in AROM for a in seq) / n
    polar = sum(a in POLAR for a in seq) / n

    return np.r_[comp, len(seq), charge, hydrophobic, aromatic, polar]

def make_X(table, method):
    return np.vstack([
        make_feature(seq, method)
        for seq in table["sequence"]
    ])

parser = argparse.ArgumentParser()
parser.add_argument("--species", required=True,
                    choices=["EC", "SA", "PA", "KP"])
parser.add_argument("--split", required=True, type=int,
                    choices=range(5))
args = parser.parse_args()

inner = ROOT / "inner_splits" / args.species / f"split_{args.split}"
outer = ROOT / "splits" / args.species
out = ROOT / "aa_baseline_v1" / args.species / f"split_{args.split}"

if out.exists():
    raise SystemExit(f"输出已存在，停止覆盖：{out}")

inner_train = pd.read_csv(inner / "inner_train.csv")
validation = pd.read_csv(inner / "validation.csv")
outer_train = pd.read_csv(
    outer / f"split_{args.split}_train.csv"
)
outer_test = pd.read_csv(
    outer / f"split_{args.split}_test.csv"
)

methods = ["AA", "AA_length", "AA_physchem"]
rows = []

for method in methods:
    scaler = StandardScaler().fit(
        make_X(inner_train, method)
    )
    X_train = scaler.transform(make_X(inner_train, method))
    X_val = scaler.transform(make_X(validation, method))

    y_train = inner_train["log10_mic"].to_numpy(float)
    y_val = validation["log10_mic"].to_numpy(float)

    for alpha in ALPHAS:
        model = Ridge(
            alpha=float(alpha),
            solver="lsqr",
            max_iter=100000,
            tol=1e-10
        )
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        mse = np.mean((y_val - pred) ** 2)

        rows.append({
            "species": args.species,
            "split": args.split,
            "method": method,
            "alpha": float(alpha),
            "rmse": float(np.sqrt(mse)),
            "mae": float(mean_absolute_error(y_val, pred)),
            "r2": float(1 - mse / np.var(y_val)),
            "spearman": float(
                spearmanr(y_val, pred).statistic
            )
        })

    print("完成验证：", method, flush=True)

grid = pd.DataFrame(rows)
best = grid.loc[
    grid.groupby("method")["rmse"].idxmin()
].copy()
best["grid_boundary"] = best["alpha"].isin(
    [ALPHAS[0], ALPHAS[-1]]
)

metrics = []
predictions = outer_test[
    ["sample_id", "sequence", "log10_mic"]
].copy()

for row in best.itertuples(index=False):
    method = row.method

    scaler = StandardScaler().fit(
        make_X(outer_train, method)
    )
    X_train = scaler.transform(
        make_X(outer_train, method)
    )
    X_test = scaler.transform(
        make_X(outer_test, method)
    )

    model = Ridge(
        alpha=float(row.alpha),
        solver="lsqr",
        max_iter=100000,
        tol=1e-10
    )
    model.fit(
        X_train,
        outer_train["log10_mic"].to_numpy(float)
    )

    pred = model.predict(X_test)
    y_test = outer_test["log10_mic"].to_numpy(float)
    mse = np.mean((y_test - pred) ** 2)

    metrics.append({
        "species": args.species,
        "split": args.split,
        "method": method,
        "alpha": float(row.alpha),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_test, pred)),
        "r2": float(1 - mse / np.var(y_test)),
        "spearman": float(
            spearmanr(y_test, pred).statistic
        ),
        "n_train": len(outer_train),
        "n_test": len(outer_test)
    })

    predictions[method] = pred
    print("完成外层：", method, flush=True)

out.mkdir(parents=True)
grid.to_csv(out / "validation_grid.csv", index=False)
best.to_csv(out / "validation_best.csv", index=False)
pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
predictions.to_csv(out / "predictions.csv", index=False)

(out / "config.json").write_text(json.dumps({
    "species": args.species,
    "split": args.split,
    "methods": methods,
    "alpha_grid": ALPHAS.tolist(),
    "solver": "lsqr",
    "outer_test_used_for_selection": False
}, indent=2))

print("保存位置：", out)
