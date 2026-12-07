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
source = ROOT / "controlled_outer_summary/all_outer_results.csv"
out = ROOT / "controlled_outer_figures"
out.mkdir(exist_ok=True)

df = pd.read_csv(source)
methods = [
    "Top5", "Top10", "Top20",
    "Tail_after5", "Tail_after10", "Tail_after20", "Full_white"
]
labels = [
    "Top 5", "Top 10", "Top 20",
    "Tail >5", "Tail >10", "Tail >20", "Full white"
]
species_names = {
    "EC": "E. coli",
    "SA": "S. aureus",
    "PA": "P. aeruginosa",
    "KP": "K. pneumoniae"
}

assert len(df) == 160
assert not df.duplicated(["species", "split", "method"]).any()

# 从各split的参照分数重新计算配对差值。
baseline = df[df.method == "PCA_supported"][
    ["species", "split", "r2"]
].rename(columns={"r2": "reference_r2"})
data = df.merge(
    baseline, on=["species", "split"], validate="many_to_one"
)
data["paired_delta_r2"] = data.r2 - data.reference_r2
assert np.allclose(
    data.paired_delta_r2, data.delta_r2_vs_supported
)
data.to_csv(out / "paired_delta_plot_data.csv", index=False)

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42
})

fig, axes = plt.subplots(
    2, 2, figsize=(13, 9), sharey=True
)
colors = ["#0072B2"] * 3 + ["#D55E00"] * 3 + ["#6A3D9A"]
offsets = np.linspace(-0.16, 0.16, 5)

for ax, species in zip(axes.flat, ["EC", "SA", "PA", "KP"]):
    sub = data[data.species == species]
    ax.axhline(0, color="black", linewidth=1, linestyle="--")

    for x, method, color in zip(range(7), methods, colors):
        values = sub[sub.method == method].sort_values("split")
        assert values["split"].tolist() == list(range(5))
        y = values.paired_delta_r2.to_numpy()
        ax.scatter(
            x + offsets, y, color=color, s=32,
            alpha=0.8, zorder=3
        )
        ax.errorbar(
            x, y.mean(), yerr=y.std(ddof=1),
            fmt="D", color="black", markersize=5,
            capsize=4, linewidth=1.3, zorder=4
        )

    ax.set_title(species_names[species], fontstyle="italic")
    ax.set_xticks(range(7), labels, rotation=35, ha="right")
    ax.set_ylabel("Paired change in test R²")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

fig.suptitle(
    "Controlled scaling: outer-test change relative to PCA_supported",
    fontsize=13
)
fig.text(
    0.5, 0.02,
    "Colored points: five splits. Black diamonds: mean; bars: sample SD, not confidence intervals.\n"
    "Negative values indicate lower R² than the corresponding reference.",
    ha="center", fontsize=10
)
fig.tight_layout(rect=[0, 0.08, 1, 0.95])

fig.savefig(
    out / "controlled_outer_paired_delta_r2.png",
    dpi=300, bbox_inches="tight"
)
fig.savefig(
    out / "controlled_outer_paired_delta_r2.pdf",
    bbox_inches="tight"
)
plt.close(fig)

print("绘图完成，保存位置：", out)
print("已生成PNG、PDF和绘图数据CSV；未修改实验结果。")
