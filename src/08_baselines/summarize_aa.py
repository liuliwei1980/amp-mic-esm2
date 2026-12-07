# --- path bootstrap (public release; see config/paths.py) ---
import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = Path(os.environ.get("AMP_MIC_BASE", _REPO_ROOT)).resolve()
WORK = Path(os.environ.get("AMP_MIC_WORK", BASE / "AMP_MIC_ESM2_final")).resolve()
# --- end path bootstrap ---

from pathlib import Path
import pandas as pd

ROOT = WORK
rows = []

for species in ["EC", "SA", "PA", "KP"]:
    for split in range(5):
        path = ROOT / "aa_baseline_v1" / species / f"split_{split}" / "metrics.csv"
        table = pd.read_csv(path)
        assert len(table) == 3
        rows.append(table)

data = pd.concat(rows, ignore_index=True)

summary = data.groupby(["species", "method"]).agg(
    n_splits=("split", "nunique"),
    rmse_mean=("rmse", "mean"),
    rmse_std=("rmse", "std"),
    mae_mean=("mae", "mean"),
    mae_std=("mae", "std"),
    r2_mean=("r2", "mean"),
    r2_std=("r2", "std"),
    spearman_mean=("spearman", "mean"),
    spearman_std=("spearman", "std"),
    alpha_median=("alpha", "median"),
).reset_index()

out = ROOT / "aa_baseline_summary"
out.mkdir(exist_ok=True)

data.to_csv(out / "all_aa_results.csv", index=False)
summary.to_csv(out / "aa_summary_by_species.csv", index=False)

print(summary.to_string(index=False))
print("保存位置：", out)
