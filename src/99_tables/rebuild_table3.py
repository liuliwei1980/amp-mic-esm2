#!/usr/bin/env python3
"""Rebuild Table 3 from the archived per-split records and check it.

Reads ``results/main/raw/<species>/split_<k>/metrics.csv`` (the untouched
outputs of ``src/03_probe/evaluate_selected.py``), aggregates R^2 across the five
outer splits with a sample standard deviation (``ddof=1``, as stated in §2.8),
and compares the result against the values printed in Table 3.

Exit status is 0 when every cell matches to three decimals, 1 otherwise.

Usage
-----
    python src/99_tables/rebuild_table3.py
    python src/99_tables/rebuild_table3.py --csv out/table3_rebuilt.csv
"""

from __future__ import annotations

import argparse
import csv
import statistics as stats
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW = REPO_ROOT / "results" / "main" / "raw"

SPECIES = ("EC", "SA", "PA", "KP")

#: Table 3 of the manuscript, as printed: (mean, SD) of outer-test R^2.
PAPER = {
    ("Raw", "OLS"): {
        "EC": (-0.309, 0.165), "SA": (-0.576, 0.201),
        "PA": (-1.714, 0.426), "KP": (-5.960, 2.842),
    },
    ("Raw", "Ridge"): {
        "EC": (0.339, 0.039), "SA": (0.253, 0.052),
        "PA": (0.181, 0.076), "KP": (0.331, 0.119),
    },
    ("PCA", "OLS"): {
        "EC": (0.281, 0.047), "SA": (0.211, 0.036),
        "PA": (0.169, 0.068), "KP": (0.256, 0.113),
    },
    ("PCA", "Ridge"): {
        "EC": (0.319, 0.060), "SA": (0.230, 0.048),
        "PA": (0.178, 0.077), "KP": (0.304, 0.125),
    },
    ("PCA_whiten", "OLS"): {
        "EC": (0.281, 0.047), "SA": (0.211, 0.036),
        "PA": (0.169, 0.068), "KP": (0.256, 0.113),
    },
    ("PCA_whiten", "Ridge"): {
        "EC": (0.293, 0.050), "SA": (0.209, 0.041),
        "PA": (0.165, 0.069), "KP": (0.260, 0.104),
    },
}

#: Row labels as they appear in the manuscript.
ROW_LABEL = {("Raw", "OLS"): "Raw OLS", ("Raw", "Ridge"): "Raw Ridge"}


def collect() -> dict[tuple[str, str, str], list[float]]:
    """Return {(species, method, regressor): [r2 per split]}."""
    buckets: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    files = sorted(RAW.glob("*/split_*/metrics.csv"))
    if not files:
        sys.exit(f"没有找到任何 metrics.csv，请检查 {RAW}")
    for path in files:
        with path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                buckets[(row["species"], row["method"], row["regressor"])].append(
                    float(row["r2"])
                )
    return buckets


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=None, help="also write the rebuilt table here")
    args = ap.parse_args()

    buckets = collect()

    print(f"数据来源: {RAW}")
    print(f"共 {len(buckets)} 个 (物种, 方法, 回归器) 组合\n")
    header = f"{'Method':<18}" + "".join(f"{'':2}{sp:^16}" for sp in SPECIES)
    print(header)
    print("-" * len(header))

    failures = []
    out_rows = []
    for (method, regressor), per_species in PAPER.items():
        cells = []
        for sp in SPECIES:
            values = buckets.get((sp, method, regressor), [])
            if len(values) != 5:
                failures.append(f"{sp} {method}/{regressor}: 期望 5 个 split，实际 {len(values)}")
                cells.append("missing".center(16))
                continue
            mean, sd = stats.mean(values), stats.stdev(values)
            want_mean, want_sd = per_species[sp]
            ok = round(mean, 3) == round(want_mean, 3) and round(sd, 3) == round(want_sd, 3)
            if not ok:
                failures.append(
                    f"{sp} {method}/{regressor}: 复算 {mean:.3f}±{sd:.3f} "
                    f"vs 论文 {want_mean:.3f}±{want_sd:.3f}"
                )
            cells.append(f"{mean:+.3f}±{sd:.3f}".center(16))
            out_rows.append({
                "method": method, "regressor": regressor, "species": sp,
                "r2_mean": round(mean, 6), "r2_sd": round(sd, 6),
                "paper_mean": want_mean, "paper_sd": want_sd, "match": ok,
            })
        label = ROW_LABEL.get((method, regressor), f"{method} {regressor}")
        print(f"{label:<18}" + "".join(cells))

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
            w.writeheader()
            w.writerows(out_rows)
        print(f"\n已写出: {args.csv}")

    print()
    if failures:
        print(f"❌ {len(failures)} 处与论文不一致:")
        for msg in failures:
            print("  -", msg)
        return 1
    print("✅ 表 3 的 24 个单元格全部与论文一致（三位小数）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
