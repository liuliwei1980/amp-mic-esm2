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

# 从逐split结果读取，不依赖汇总表。
frames = []
for species in ["EC", "SA", "PA", "KP"]:
    for split in range(5):
        path = (
            ROOT / "test_results" / species
            / f"split_{split}" / "metrics.csv"
        )
        table = pd.read_csv(path)
        assert table.species.eq(species).all()
        assert table["split"].eq(split).all()
        frames.append(table)

data = pd.concat(frames, ignore_index=True)
methods = ["Raw", "PCA", "PCA_whiten"]
data = data[data.method.isin(methods)].copy()

assert len(data) == 120
assert not data.duplicated(
    ["species", "split", "method", "regressor"]
).any()
assert np.isfinite(data[["rmse", "r2"]]).all().all()

species_names = {
    "EC": "E. coli",
    "SA": "S. aureus",
    "PA": "P. aeruginosa",
    "KP": "K. pneumoniae"
}
groups = [
    (method, regressor)
    for method in methods
    for regressor in ["OLS", "Ridge"]
]
labels = [
    "Raw\nOLS", "Raw\nRidge",
    "PCA\nOLS", "PCA\nRidge",
    "Whiten\nOLS", "Whiten\nRidge"
]
colors = ["#0072B2", "#D55E00", "#009E73"]
offsets = np.linspace(-0.15, 0.15, 5)

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42
})
fig, axes = plt.subplots(2, 4, figsize=(16, 8))

for column, (species, name) in enumerate(species_names.items()):
    sub = data[data.species == species]

    for row_index, metric in enumerate(["r2", "rmse"]):
        ax = axes[row_index, column]

        for x, (method, regressor) in enumerate(groups):
            values = sub[
                (sub.method == method)
                & (sub.regressor == regressor)
            ].sort_values("split")
            assert values["split"].tolist() == list(range(5))
            y = values[metric].to_numpy()
            color = colors[methods.index(method)]

            ax.scatter(
                x + offsets, y, color=color,
                s=26, alpha=0.8, zorder=3
            )
            ax.errorbar(
                x, y.mean(), yerr=y.std(ddof=1),
                fmt="D", color="black",
                markersize=4, capsize=3, zorder=4
            )

        if metric == "r2":
            ax.axhline(
                0, color="gray", linestyle="--", linewidth=0.8
            )
            ax.set_title(name, fontstyle="italic")
            ax.set_ylabel("Outer-test R²")
        else:
            ax.set_ylabel("Outer-test RMSE (log10 MIC)")
            ax.set_ylim(bottom=0)

        ax.set_xticks(range(6), labels)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

fig.suptitle(
    "Main experiment: outer-test performance",
    fontsize=14
)
fig.text(
    0.5, 0.02,
    "Colored points: five splits. Black diamonds: mean; bars: sample SD, not confidence intervals.\n"
    "Axes use panel-specific ranges. k and alpha were selected separately on internal validation.\n"
    "ZCA is omitted because it is prediction-equivalent to matched PCA whitening.",
    ha="center", fontsize=10
)
fig.tight_layout(rect=[0, 0.12, 1, 0.95])

fig.savefig(
    OUT / "main_outer_performance.png",
    dpi=300, bbox_inches="tight"
)
fig.savefig(
    OUT / "main_outer_performance.pdf",
    bbox_inches="tight"
)
plt.close(fig)
data.to_csv(OUT / "main_outer_plot_data.csv", index=False)

print("检查通过：20组，120行主实验绘图数据。")
print("绘图完成，保存位置：", OUT)
