# --- path bootstrap (public release; see config/paths.py) ---
import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = Path(os.environ.get("AMP_MIC_BASE", _REPO_ROOT)).resolve()
WORK = Path(os.environ.get("AMP_MIC_WORK", BASE / "AMP_MIC_ESM2_final")).resolve()
# --- end path bootstrap ---

from pathlib import Path
import numpy as np
import pandas as pd

root = WORK
rows = []
methods = {
    "PCA_supported", "Full_white",
    "Top5", "Top10", "Top20",
    "Tail_after5", "Tail_after10", "Tail_after20"
}

for species in ["EC", "SA", "PA", "KP"]:
    for split in range(5):
        folder = root / "controlled_outer_v1" / species / f"split_{split}"
        metrics = pd.read_csv(folder / "metrics.csv")
        predictions = pd.read_csv(folder / "predictions.csv")
        assert len(metrics) == 8
        assert set(metrics.method) == methods
        assert metrics.species.eq(species).all()
        assert metrics["split"].eq(split).all()

        y = predictions.log10_mic.to_numpy()
        for row in metrics.itertuples(index=False):
            pred = predictions[row.method].to_numpy()
            assert np.isfinite(pred).all()
            mse = np.mean((y - pred) ** 2)
            assert np.isclose(row.rmse, np.sqrt(mse))
            assert np.isclose(row.r2, 1 - mse / np.var(y))

        baseline = metrics.loc[metrics.method == "PCA_supported"].iloc[0]
        metrics["delta_r2_vs_supported"] = metrics.r2 - baseline.r2
        metrics["delta_rmse_vs_supported"] = metrics.rmse - baseline.rmse
        rows.append(metrics)

results = pd.concat(rows, ignore_index=True)
summary = results.groupby(["species", "method"]).agg(
    n_splits=("split", "nunique"),
    rmse_mean=("rmse", "mean"),
    rmse_std=("rmse", "std"),
    r2_mean=("r2", "mean"),
    r2_std=("r2", "std"),
    delta_r2_mean=("delta_r2_vs_supported", "mean"),
    delta_r2_std=("delta_r2_vs_supported", "std"),
).reset_index()

out = root / "controlled_outer_summary"
assert not out.exists(), "汇总目录已存在，停止以免覆盖"
out.mkdir()
results.to_csv(out / "all_outer_results.csv", index=False)
summary.to_csv(out / "outer_summary_by_species.csv", index=False)

print("检查通过：20组，160行；保存预测与RMSE、R²一致。")
print(summary.to_string(index=False))
print("\n保存位置：", out)
print("带运行警告的行数：",
      results["warnings"].fillna("").astype(str).str.len().gt(0).sum())
