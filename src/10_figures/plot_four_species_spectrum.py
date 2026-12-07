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

species_names = {
    "EC": "E. coli",
    "SA": "S. aureus",
    "PA": "P. aeruginosa",
    "KP": "K. pneumoniae"
}
colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
records = []

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42
})
fig, axes = plt.subplots(2, 4, figsize=(16, 8))

for column, (species, name) in enumerate(species_names.items()):
    for split in range(5):
        source = (
            ROOT / "information_spectrum" / species
            / f"split_{split}" / "pc_information_spectrum.csv"
        )
        table = pd.read_csv(source)
        required = {
            "pc", "eigenvalue", "variance_ratio",
            "cumulative_variance", "numerically_valid"
        }
        assert required <= set(table.columns), str(source)

        assert np.isfinite(
            table[["eigenvalue", "variance_ratio", "cumulative_variance"]]
        ).all().all()
        assert np.allclose(
            table.cumulative_variance,
            table.variance_ratio.cumsum()
        )
        assert np.all(np.diff(table.cumulative_variance) >= -1e-12)
        assert np.isclose(table.cumulative_variance.iloc[-1], 1.0)

        valid = (
            table.numerically_valid.astype(str).str.lower().eq("true")
            & table.eigenvalue.gt(0)
        )
        assert valid.any(), str(source)

        axes[0, column].plot(
            table.loc[valid, "pc"],
            table.loc[valid, "eigenvalue"],
            color=colors[split], linewidth=1.2,
            alpha=0.8, label=f"Split {split}"
        )
        axes[1, column].plot(
            table.pc, table.cumulative_variance,
            color=colors[split], linewidth=1.2, alpha=0.8
        )

        table = table.copy()
        table["species"] = species
        table["split"] = split
        records.append(table)

    upper, lower = axes[:, column]
    upper.set_title(name, fontstyle="italic")
    upper.set_xscale("log")
    upper.set_yscale("log")
    upper.set_xlabel("Principal component index (log scale)")
    upper.set_ylabel("Training eigenvalue (log scale)")

    lower.set_xscale("log")
    lower.set_ylim(0, 1.02)
    lower.axhline(0.90, color="gray", linestyle="--", linewidth=0.8)
    lower.axhline(0.95, color="black", linestyle=":", linewidth=0.8)
    lower.set_xlabel("Principal component index (log scale)")
    lower.set_ylabel("Cumulative explained variance")

    for ax in [upper, lower]:
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(
    handles, labels, loc="upper center",
    bbox_to_anchor=(0.5, 0.95), ncol=5, frameon=False
)
fig.suptitle("ESM-2 variance spectra fitted on inner training sets", y=0.99)
fig.text(
    0.5, 0.02,
    "Top: numerically valid eigenvalues. Bottom: cumulative explained variance.\n"
    "Dashed line: 90%; dotted line: 95%. Each curve represents one split.",
    ha="center", fontsize=10
)
fig.tight_layout(rect=[0, 0.09, 1, 0.89])

fig.savefig(OUT / "four_species_spectrum.png", dpi=300, bbox_inches="tight")
fig.savefig(OUT / "four_species_spectrum.pdf", bbox_inches="tight")
plt.close(fig)

pd.concat(records, ignore_index=True).to_csv(
    OUT / "four_species_spectrum_source.csv", index=False
)
print("检查通过：四菌种、20组谱数据。")
print("已生成PNG、PDF和绘图源数据。")
print("保存位置：", OUT)
