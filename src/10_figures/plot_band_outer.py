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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = WORK
OUT = ROOT / "paper_figures"
OUT.mkdir(exist_ok=True)

frames = []
for species in ["EC", "SA", "PA", "KP"]:
    for split in range(5):
        path = (
            ROOT / "band_test_results" / species
            / f"split_{split}" / "metrics.csv"
        )
        table = pd.read_csv(path)
        assert table.species.eq(species).all()
        assert table["split"].eq(split).all()
        frames.append(table)

data = pd.concat(frames, ignore_index=True)
bands = ["PC_1_16", "PC_17_64", "PC_65_256", "PC_1_256"]

ridge = data[
    data.band.isin(bands) & data.regressor.eq("Ridge")
].copy()
baseline = data[
    data.band.eq("Train_mean") & data.regressor.eq("Baseline")
].copy()

assert len(ridge) == 80 and len(baseline) == 20
assert not ridge.duplicated(["species", "split", "band"]).any()
assert not baseline.duplicated(["species", "split"]).any()
assert np.isfinite(ridge[["r2", "rmse"]]).all().all()

names = {
    "EC": "E. coli", "SA": "S. aureus",
    "PA": "P. aeruginosa", "KP": "K. pneumoniae"
}
labels = ["PC 1–16", "PC 17–64", "PC 65–256", "PC 1–256"]
colors = ["#0072B2", "#D55E00", "#009E73", "#6A3D9A"]
offsets = np.linspace(-0.15, 0.15, 5)

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42
})
fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)

for ax, (species, name) in zip(axes.flat, names.items()):
    sub = ridge[ridge.species == species]
    ax.axhline(0, color="gray", linestyle=":", linewidth=0.8)

    mean_baseline = baseline.loc[
        baseline.species == species, "r2"
    ].mean()
    ax.axhline(
        mean_baseline, color="black",
        linestyle="--", linewidth=1
    )

    for x, (band, color) in enumerate(zip(bands, colors)):
        values = sub[sub.band == band].sort_values("split")
        assert values["split"].tolist() == list(range(5))
        y = values.r2.to_numpy()

        ax.scatter(
            x + offsets, y, color=color,
            s=30, alpha=0.8, zorder=3
        )
        ax.errorbar(
            x, y.mean(), yerr=y.std(ddof=1),
            fmt="D", color="black",
            markersize=5, capsize=4, zorder=4
        )

    ax.set_title(name, fontstyle="italic")
    ax.set_xticks(range(4), labels)
    ax.set_ylabel("Outer-test R²")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

fig.suptitle("Principal-component subspaces: Ridge outer-test performance")
fig.text(
    0.5, 0.02,
    "Colored points: five splits. Black diamonds: mean; bars: sample SD, not confidence intervals.\n"
    "Dashed line: mean train-mean baseline R². Dotted line: R² = 0.\n"
    "Alpha was selected separately for each subspace. PC 1–256 contains the first three bands.",
    ha="center", fontsize=9
)
fig.tight_layout(rect=[0, 0.13, 1, 0.94])
fig.savefig(OUT / "band_outer_ridge.png", dpi=300, bbox_inches="tight")
fig.savefig(OUT / "band_outer_ridge.pdf", bbox_inches="tight")
plt.close(fig)

pd.concat([ridge, baseline], ignore_index=True).to_csv(
    OUT / "band_outer_plot_data.csv", index=False
)
print("检查通过：80行谱段Ridge结果、20行基线结果。")
print("绘图完成，保存位置：", OUT)
