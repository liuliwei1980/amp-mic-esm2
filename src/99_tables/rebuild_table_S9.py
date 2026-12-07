#!/usr/bin/env python3
"""Rebuild Table S9A / S9B from the archived per-split records and check them.

Table S9A has two paired columns:

* ``Delta_R2_PC1_256_minus_PC1_16`` -- Ridge on the joint subspace of the first
  256 principal components minus Ridge on the first 16, within the same species
  and split.  Source: ``results/bands/all_band_test_results.csv``.
* ``Delta_R2_Whitened_minus_PCA_k64`` -- whitened minus unwhitened PCA at k = 64,
  α selected independently per branch.  Source: ``results/paired/all_paired_deltas.csv``.

The ``Mean ± SD`` rows use the sample standard deviation (``ddof=1``), as stated
in §2.8 of the manuscript.

Table S9B is KP split 4 with full whitening versus the unscaled reference in the
same threshold-retained subspace.  Source: ``results/scaling/all_outer_results.csv``.

Exit status is 0 when every cell matches the archived CSV to 1e-9, 1 otherwise.
Pass ``--write`` to regenerate the three CSVs from the records instead of only
checking them (use this only after confirming the records themselves are final).

Usage
-----
    python src/99_tables/rebuild_table_S9.py
    python src/99_tables/rebuild_table_S9.py --write
"""

from __future__ import annotations

import argparse
import csv
import statistics as stats
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "results"
TABLES = RESULTS / "tables"

SPECIES = ("EC", "SA", "PA", "KP")
SPLITS = range(5)
TOL = 1e-9

S9A_SPLIT = TABLES / "Table_S9A_split_level.csv"
S9A_MEAN = TABLES / "Table_S9A_mean_SD.csv"
S9B = TABLES / "Table_S9B_KP_split4.csv"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def build_s9a() -> dict[tuple[str, int], tuple[float, float]]:
    bands: dict[tuple[str, int, str], float] = {}
    for row in read_csv(RESULTS / "bands" / "all_band_test_results.csv"):
        if row["regressor"] != "Ridge":
            continue
        if row["band"] not in ("PC_1_16", "PC_1_256"):
            continue
        bands[(row["species"], int(row["split"]), row["band"])] = float(row["r2"])

    paired: dict[tuple[str, int], float] = {}
    for row in read_csv(RESULTS / "paired" / "all_paired_deltas.csv"):
        if row["regressor"] != "Ridge":
            continue
        paired[(row["species"], int(row["split"]))] = float(
            row["delta_r2_whiten_minus_pca"]
        )

    out: dict[tuple[str, int], tuple[float, float]] = {}
    for species in SPECIES:
        for split in SPLITS:
            key = (species, split)
            if key not in paired:
                sys.exit(f"缺少配对记录：{species} split {split}")
            if (species, split, "PC_1_256") not in bands:
                sys.exit(f"缺少分段记录：{species} split {split}")
            joint = bands[(species, split, "PC_1_256")]
            top = bands[(species, split, "PC_1_16")]
            out[key] = (joint - top, paired[key])
    return out


def build_s9b() -> dict[str, dict[str, float]]:
    rows = read_csv(RESULTS / "scaling" / "all_outer_results.csv")
    want = {"PCA_supported", "Full_white"}
    picked = {
        r["method"]: r
        for r in rows
        if r["species"] == "KP" and int(r["split"]) == 4 and r["method"] in want
    }
    if set(picked) != want:
        sys.exit("results/scaling/all_outer_results.csv 中缺少 KP split 4 的两条记录")
    out = {}
    for method, r in picked.items():
        out[method] = {
            "r2": float(r["r2"]),
            "rmse": float(r["rmse"]),
            "alpha": float(r["alpha"]),
            "n_retained": int(r["n_retained"]),
        }
    return out


def check_s9a(computed: dict[tuple[str, int], tuple[float, float]]) -> list[str]:
    problems: list[str] = []
    recorded: dict[tuple[str, int], tuple[float, float]] = {}
    for row in read_csv(S9A_SPLIT):
        key = (row["Species"], int(row["Split"]))
        recorded[key] = (
            float(row["Delta_R2_PC1_256_minus_PC1_16"]),
            float(row["Delta_R2_Whitened_minus_PCA_k64"]),
        )
    if set(recorded) != set(computed):
        problems.append("S9A split-level 行集合与记录不一致")
    for key in sorted(computed):
        got = computed[key]
        exp = recorded.get(key)
        if exp is None:
            continue
        for label, a, b in (
            ("PC1-256 minus PC1-16", got[0], exp[0]),
            ("whitened minus PCA k=64", got[1], exp[1]),
        ):
            if abs(a - b) > TOL:
                problems.append(f"S9A {key[0]} split {key[1]} {label}: 记录 {b:.6f} / 复算 {a:.6f}")

    by_species: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for (species, _split), value in computed.items():
        by_species[species].append(value)
    recorded_mean = {
        row["Species"]: (
            float(row["Delta_R2_PC1_256_minus_PC1_16_mean"]),
            float(row["Delta_R2_PC1_256_minus_PC1_16_std"]),
            float(row["Delta_R2_Whitened_minus_PCA_k64_mean"]),
            float(row["Delta_R2_Whitened_minus_PCA_k64_std"]),
        )
        for row in read_csv(S9A_MEAN)
    }
    for species in SPECIES:
        values = by_species[species]
        got = (
            stats.mean(v[0] for v in values),
            stats.stdev(v[0] for v in values),
            stats.mean(v[1] for v in values),
            stats.stdev(v[1] for v in values),
        )
        exp = recorded_mean.get(species)
        if exp is None:
            problems.append(f"S9A mean/SD 缺少 {species}")
            continue
        for i, label in enumerate(("mean(col1)", "SD(col1)", "mean(col2)", "SD(col2)")):
            if abs(got[i] - exp[i]) > TOL:
                problems.append(
                    f"S9A mean/SD {species} {label}: 记录 {exp[i]:.6f} / 复算 {got[i]:.6f}"
                )
    return problems


def check_s9b(computed: dict[str, dict[str, float]]) -> list[str]:
    problems: list[str] = []
    recorded = {row["Method"]: row for row in read_csv(S9B)}
    if set(recorded) != set(computed):
        return ["S9B 行集合与记录不一致"]
    for method in ("PCA_supported", "Full_white"):
        r = recorded[method]
        c = computed[method]
        for label, a, b in (
            ("Outer_test_R2", c["r2"], float(r["Outer_test_R2"])),
            ("Outer_test_RMSE", c["rmse"], float(r["Outer_test_RMSE"])),
            ("Selected_alpha", c["alpha"], float(r["Selected_alpha"])),
            ("Retained_dimensions", c["n_retained"], float(r["Retained_dimensions"])),
        ):
            if abs(a - b) > TOL:
                problems.append(f"S9B {method} {label}: 记录 {b} / 复算 {a}")
    delta = computed["Full_white"]["r2"] - computed["PCA_supported"]["r2"]
    if abs(delta + 1.451) > 0.001:
        problems.append(f"S9B 配对差应为约 -1.451，复算为 {delta:.4f}")
    return problems


def write_tables(computed: dict[tuple[str, int], tuple[float, float]],
                 s9b: dict[str, dict[str, float]]) -> None:
    with S9A_SPLIT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "Species", "Split",
            "Delta_R2_PC1_256_minus_PC1_16",
            "Delta_R2_Whitened_minus_PCA_k64",
        ])
        for species in SPECIES:
            for split in SPLITS:
                a, b = computed[(species, split)]
                writer.writerow([species, split, repr(a), repr(b)])

    with S9A_MEAN.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "Species",
            "Delta_R2_PC1_256_minus_PC1_16_mean",
            "Delta_R2_PC1_256_minus_PC1_16_std",
            "Delta_R2_Whitened_minus_PCA_k64_mean",
            "Delta_R2_Whitened_minus_PCA_k64_std",
        ])
        for species in SPECIES:
            values = [computed[(species, s)] for s in SPLITS]
            writer.writerow([
                species,
                repr(stats.mean(v[0] for v in values)),
                repr(stats.stdev(v[0] for v in values)),
                repr(stats.mean(v[1] for v in values)),
                repr(stats.stdev(v[1] for v in values)),
            ])

    with S9B.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "Method", "Outer_test_R2", "Outer_test_RMSE",
            "Selected_alpha", "Retained_dimensions",
        ])
        for method in ("PCA_supported", "Full_white"):
            c = s9b[method]
            writer.writerow([
                method, repr(c["r2"]), repr(c["rmse"]),
                repr(c["alpha"]), c["n_retained"],
            ])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true",
                    help="overwrite the three CSVs with values recomputed from the records")
    args = ap.parse_args()

    s9a = build_s9a()
    s9b = build_s9b()

    if args.write:
        write_tables(s9a, s9b)
        print(f"已从逐 split 记录重写 {S9A_SPLIT.name}、{S9A_MEAN.name}、{S9B.name}")

    problems = check_s9a(s9a) + check_s9b(s9b)

    print("\nTable S9A — ΔR² (PC1–256 − PC1–16 | whitened − PCA, k=64)")
    for species in SPECIES:
        values = [s9a[(species, s)] for s in SPLITS]
        print(
            f"  {species}  "
            f"{stats.mean(v[0] for v in values):+.4f} ± {stats.stdev(v[0] for v in values):.4f}   "
            f"{stats.mean(v[1] for v in values):+.4f} ± {stats.stdev(v[1] for v in values):.4f}"
        )
    print("\nTable S9B — KP split 4")
    for method in ("PCA_supported", "Full_white"):
        c = s9b[method]
        print(f"  {method:14s} R²={c['r2']:+.4f}  RMSE={c['rmse']:.4f}  "
              f"α={c['alpha']:g}  d={c['n_retained']}")
    print(f"  paired ΔR² = {s9b['Full_white']['r2'] - s9b['PCA_supported']['r2']:+.4f}")

    if problems:
        print(f"\n❌ {len(problems)} 处不一致：")
        for p in problems:
            print("   ", p)
        return 1
    print("\n✅ Table S9 三份 CSV 与逐 split 记录完全一致")
    return 0


if __name__ == "__main__":
    sys.exit(main())
