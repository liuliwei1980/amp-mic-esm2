# Results

Every number in the manuscript can be traced to a file in this folder. The files
are the verbatim outputs of the scripts in `src/`; nothing was retyped by hand.

## Table → file

| Manuscript | File | Produced by |
|---|---|---|
| Table 2 (effective rank, 90 %/95 % dimensions) | `spectrum/all_spectrum_summary.csv` | `src/04_spectrum/analyze_information_spectrum.py` |
| Table 3 (outer-test R², main experiment) | `main/performance_mean_std.csv` | `src/03_probe/evaluate_selected.py` → aggregated |
| Table 4 (spectral-band prediction) | `bands/band_test_summary.csv` | `src/05_bands/evaluate_bands.py` |
| Table 5 (ΔR² whitened − unwhitened, k = 64) | `paired/paired_delta_summary.csv` | `src/06_fixed_k64/paired_fixed_k64.py` |
| Table 6 (controlled scaling, outer test) | `scaling/outer_summary_by_species.csv` | `src/07_scaling/summarize_controlled_outer.py` |
| Table S1 (sample sizes per split) | `splits/inner_split_summary.csv` | `src/01_splits/build_inner_split.py` |
| Table S2 (controlled scaling, inner validation) | `scaling/all_validation_best.csv` | `src/07_scaling/controlled_scaling_robust.py` |
| Table S3 (controlled ablations, outer test) | `scaling/all_outer_results.csv` | `src/07_scaling/evaluate_controlled_outer.py` |
| Table S4 (selected k and α per split) | `main/all_test_results.csv` — pivot on `species, split, method, regressor` and read `k`, `alpha` | `src/03_probe/evaluate_selected.py` |
| Table S5 (selected α per band) | `spectrum/all_band_summary.csv` | `src/05_bands/band_prediction_all.py` |
| Table S6 (AA / AA+Length / AA+PhysChem) | `baselines/aa_summary_by_species.csv`, `baselines/aa_vs_esm2_comparison.csv` | `src/08_baselines/summarize_aa.py` |
| Table S7 (whitening sensitivity at fixed α) | `fixed_alpha/ridge_summary.csv` | `src/06_fixed_k64/fixed_alpha_k64.py` |
| Table S8 (matched Top-k / Tail-k) | `top_tail/summary_by_species.csv` (validation), `top_tail/outer_summary_by_species.csv` (outer) | `src/09_top_tail/evaluate_matched_top_tail_outer.py` |
| Table S9 (paired split-level differences) | `tables/Table_S9A_split_level.csv`, `tables/Table_S9A_mean_SD.csv`, `tables/Table_S9B_KP_split4.csv` | derived from `spectrum/` and `paired/`; recompute with `src/99_tables/rebuild_table_S9.py` (add `--write` to regenerate the CSVs) |

## Figure → file

| Manuscript | Script |
|---|---|
| Fig. 1 (eigenvalue spectra, four species) | `src/10_figures/plot_four_species_spectrum.py` |
| Fig. 2 (outer-test R² and RMSE) | `src/10_figures/plot_main_outer.py` |
| Fig. 3 (prediction from component subspaces) | `src/10_figures/plot_band_outer.py` |
| Fig. 4 (paired whitening comparison, k = 64) | `src/10_figures/plot_fixed_k64.py` |
| Fig. 5 (paired outer-test differences, controlled scaling) | `src/10_figures/plot_controlled_outer.py` |
| Fig. S1 (zoom on the small differences) | `src/10_figures/plot_controlled_outer_top.py` |

## Sample lists, tuning grids and frozen records

| Folder | Content |
|---|---|
| `splits/lists/<species>/split_<k>_{train,test}.csv` | the outer sample lists actually used, with `sample_id`, `sequence`, `embedding_row`, `mic_uM`, `log10_mic` (40 files) |
| `splits/lists/manifest.json` | SHA256 of the 40 sample lists |
| `splits/split_summary.csv`, `splits/inner_split_summary.csv` | Table S1, summarised |
| `main/tuning/<species>/split_<k>/validation_grid.csv` | every (method, k, α) inner-validation point behind Table S4 |
| `main/tuning/<species>/split_<k>/selected_parameters.csv` | the selected configuration per method — **this is the frozen parameter file** of the paper (frozen 2026-10-24) |
| `main/raw/<species>/split_<k>/parameter_source.json` | provenance for that selection: path, SHA-256 of the frozen file, `test_used_for_selection: false` |
| `scaling/inner/<species>/split_<k>/validation_grid.csv`, `validation_best.csv`, `config.json`, `scaling_factors.csv`, `implementation_checks.csv` | Table S2 records (8 branches × 25-point α grid) |
| `scaling/frozen_manifest.json` | SHA256 of the 100 frozen output records in the 20 inner-selection groups; every hashed file is present under `scaling/inner/` |

## Raw per-split records

`main/raw/{EC,SA,PA,KP}/split_{0..4}/metrics.csv` are the untouched per-split
metrics for the six main-experiment methods, and the `parameter_source.json` beside
each one records which frozen parameter file they were computed from (with its
SHA-256). `main/all_test_results.csv` is their concatenation. Both are kept so that
Table 3 can be recomputed from scratch:

```bash
python src/99_tables/rebuild_table3.py     # prints the rebuild and checks it against Table 3
```

Standard deviations everywhere are sample SDs (`ddof=1`), matching §2.8 of the
manuscript. Note that NumPy's `np.std` defaults to `ddof=0`; use `statistics.stdev`
or `pandas.Series.std()` instead.
