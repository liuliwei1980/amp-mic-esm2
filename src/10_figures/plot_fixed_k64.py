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

rows = []
for species in ["EC", "SA", "PA", "KP"]:
    for split in range(5):
        path = (
            ROOT / "paired_analysis" / species
            / f"split_{split}" / "metrics.csv"
        )
        table = pd.read_csv(path)
        assert len(table) == 4
        assert table.k.eq(64).all()
        assert table.species.eq(species).all()
        assert table["split"].eq(split).all()

        for regressor in ["OLS", "Ridge"]:
            sub = table[table.regressor == regressor]
            assert len(sub) == 2
            assert set(sub.method) == {"PCA", "PCA_whiten"}
            pca = sub.loc[sub.method == "PCA"].iloc[0]
            white = sub.loc[sub.method == "PCA_whiten"].iloc[0]
            rows.append({
                "species": species,
                "split": split,
                "regressor": regressor,
                "k": 64,
                "alpha_pca": pca.alpha,
                "alpha_whiten": white.alpha,
                "delta_r2": white.r2 - pca.r2,
                "delta_rmse": white.rmse - pca.rmse
            })

data = pd.DataFrame(rows)
assert len(data) == 40
assert np.isfinite(data[["delta_r2", "delta_rmse"]]).all().all()

names = ["EC", "SA", "PA", "KP"]
colors = ["#0072B2", "#D55E00", "#009E73", "#6A3D9A"]
offsets = np.linspace(-0.15, 0.15, 5)

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42
})
fig, axes = plt.subplots(1, 2, figsize=(11, 5))

for ax, regressor in zip(axes, ["OLS", "Ridge"]):
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    sub = data[data.regressor == regressor]

    for x, (species, color) in enumerate(zip(names, colors)):
        values = sub[sub.species == species].sort_values("split")
        assert values["split"].tolist() == list(range(5))
        y = values.delta_r2.to_numpy()
        ax.scatter(
            x + offsets, y, color=color,
            s=32, alpha=0.8, zorder=3
        )
        ax.errorbar(
            x, y.mean(), yerr=y.std(ddof=1),
            fmt="D", color="black",
            markersize=5, capsize=4, zorder=4
        )

    ax.set_title(regressor)
    ax.set_xticks(range(4), names)
    ax.set_ylabel("Paired test ΔR² (whitened minus PCA)")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

# 共用包含全部点及误差线的纵轴范围，避免放大OLS浮点误差。
summary = data.groupby(["regressor", "species"]).delta_r2.agg(
    ["mean", "std"]
)
low = min(data.delta_r2.min(), (summary["mean"] - summary["std"]).min())
high = max(data.delta_r2.max(), (summary["mean"] + summary["std"]).max())
span = max(high - low, 0.01)
for ax in axes:
    ax.set_ylim(low - span * 0.15, high + span * 0.15)

fig.suptitle("Whitening comparison within the same 64-PC subspace")
fig.text(
    0.5, 0.02,
    "Colored points: five splits. Black diamonds: mean; bars: sample SD, not confidence intervals.\n"
    "Both panels use the same y-axis range. Negative values favor unwhitened PCA.\n"
    "Ridge alpha was selected separately for each representation using internal validation.",
    ha="center", fontsize=9
)
fig.tight_layout(rect=[0, 0.18, 1, 0.92])
fig.savefig(OUT / "fixed_k64_paired_delta.png", dpi=300, bbox_inches="tight")
fig.savefig(OUT / "fixed_k64_paired_delta.pdf", bbox_inches="tight")
plt.close(fig)

data.to_csv(OUT / "fixed_k64_plot_data.csv", index=False)
print("检查通过：20组，40行配对差值。")
print("绘图完成，保存位置：", OUT)
