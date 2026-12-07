# ---------------------------------------------------------------------------
# PROTOTYPE / EXPLORATORY SCRIPT -- NOT PART OF THE MANUSCRIPT PIPELINE.
# Kept for provenance only: the outputs of this script are not reported in the
# paper, and its input handling may differ from the frozen pipeline.  Every
# number in the manuscript comes from src/01_splits -> src/03_probe/
# tune_validation.py -> src/03_probe/evaluate_selected.py.  The same note is in
# README.md, section "Notes and caveats".
# ---------------------------------------------------------------------------

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = Path("plots")
FIG.mkdir(exist_ok=True)

# 1. 平均特征值谱
eigenvalues = []
cumulative = []

for split in range(5):
    data = np.load(f"outputs/spectrum_split_{split}.npz")
    eigenvalues.append(data["eigenvalues"])
    cumulative.append(data["cumulative_ratio"])

min_len = min(len(x) for x in eigenvalues)
eig = np.array([x[:min_len] for x in eigenvalues])
cum = np.array([x[:min_len] for x in cumulative])

plt.figure(figsize=(7, 5))
plt.plot(np.arange(1, min_len + 1), eig.mean(axis=0))
plt.yscale("log")
plt.xlabel("Principal component")
plt.ylabel("Mean eigenvalue")
plt.title("ESM-2 representation eigenvalue spectrum")
plt.tight_layout()
plt.savefig(FIG / "eigenvalue_spectrum.png", dpi=300)
plt.close()

# 2. 累计解释方差
plt.figure(figsize=(7, 5))
plt.plot(np.arange(1, min_len + 1), cum.mean(axis=0))
for y in [0.90, 0.95, 0.99]:
    plt.axhline(y, linestyle="--", alpha=0.6)
plt.xlabel("Number of principal components")
plt.ylabel("Cumulative explained variance")
plt.ylim(0, 1.02)
plt.title("Cumulative explained variance")
plt.tight_layout()
plt.savefig(FIG / "cumulative_explained_variance.png", dpi=300)
plt.close()

# 3. 主成分保留曲线
ret = pd.read_csv("outputs/pc_retention_results.csv")
ret_mean = ret.groupby("k", as_index=False)["r2"].mean()

plt.figure(figsize=(7, 5))
plt.plot(ret_mean["k"], ret_mean["r2"], marker="o")
plt.xlabel("Number of retained PCs")
plt.ylabel("Mean test R²")
plt.title("Prediction performance versus retained PCs")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIG / "pc_retention_r2.png", dpi=300)
plt.close()

# 4. 删除主成分曲线
dele = pd.read_csv("outputs/pc_deletion_results.csv")
dele_mean = dele.groupby("remove_k", as_index=False)["r2"].mean()

plt.figure(figsize=(7, 5))
plt.plot(dele_mean["remove_k"], dele_mean["r2"], marker="o")
plt.xlabel("Number of leading PCs removed")
plt.ylabel("Mean test R²")
plt.title("Prediction performance after removing leading PCs")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIG / "pc_deletion_r2.png", dpi=300)
plt.close()

# 5. 白化对照曲线
white = pd.read_csv("outputs/whitening_results.csv")
white_mean = (
    white.groupby(["k", "method"], as_index=False)["r2"]
    .mean()
)

plt.figure(figsize=(7, 5))
style = {
    "PCA_no_whiten": {"color": "tab:blue", "linestyle": "--", "marker": "s", "zorder": 3},
    "PCA_whiten": {"color": "tab:orange", "linestyle": "-", "marker": "o", "zorder": 2},
}
for method, sub in white_mean.groupby("method"):
    kwargs = style.get(method, {"marker": "o"})
    plt.plot(sub["k"], sub["r2"], linewidth=2, label=method, **kwargs)

plt.xlabel("Number of retained PCs")
plt.ylabel("Mean test R²")
plt.title("PCA whitening versus non-whitening")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIG / "whitening_comparison_r2.png", dpi=300)
plt.close()

print("图表生成完成")
for p in sorted(FIG.glob("*.png")):
    print(p)
