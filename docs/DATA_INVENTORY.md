# Data inventory of the archived records

Every file listed here is a verbatim copy of an output produced by the scripts in
`src/`; nothing was retyped or recomputed for this release. Checksums are in
`ADDED_FILES.sha256`.

## Sample lists (`results/splits/lists/`)

| Path | Files | Produced by |
| --- | --- | --- |
| `<species>/split_<k>_train.csv`, `<species>/split_<k>_test.csv` | 40 | `src/01_splits/export_splits.py` |
| `manifest.json` | 1 | same |

The lists carry `sample_id`, `sequence`, `length`, `mic_uM`, `log10_mic` and
`embedding_row`; `embedding_row` indexes `data/feature_index/<species>/sequences.json`.
They are the exact inputs used by every downstream step, so the pipeline can be
resumed without re-running the homology filter.

## Feature index (`data/feature_index/<species>/sequences.json`)

Sorted list of the unique sequences in that species' cache. Row *i* of the ESM-2
embedding matrix corresponds to entry *i*. The matrices themselves are not tracked
(they are the `embeddings.zip` release asset, or regenerate with
`src/02_embed/cache_embeddings.py`).

## Inner tuning records (`results/main/tuning/`)

| Path | Files | Produced by |
| --- | --- | --- |
| `<species>/split_<k>/validation_grid.csv` | 20 | `src/03_probe/tune_validation.py` |
| `<species>/split_<k>/selected_parameters.csv` | 20 | same |

`validation_grid.csv` contains all (method, k, α) combinations evaluated on the
inner validation set; `selected_parameters.csv` contains the choice that was then
refitted on the complete outer training list. Together they are the record behind
Table S4.

## Frozen parameters and provenance (`results/main/raw/`)

| Path | Files | Produced by |
| --- | --- | --- |
| `<species>/split_<k>/metrics.csv` | 20 | `src/03_probe/evaluate_selected.py` |
| `<species>/split_<k>/parameter_source.json` | 20 | same |

`selected_parameters.csv` above **is** the frozen parameter file referred to in the
manuscript: the 20 groups were frozen on 2026-10-24 and the outer fits read only its
`k` and `alpha` columns. `parameter_source.json` is the provenance record for that
link — it stores the path, the SHA-256 of the frozen file and
`test_used_for_selection: false`. The recorded hashes match the released
`selected_parameters.csv` files exactly (20/20), so the two can be checked against
each other rather than taken on trust.

## Controlled-scaling inner records (`results/scaling/`)

| Path | Files | Produced by |
| --- | --- | --- |
| `inner/<species>/split_<k>/validation_grid.csv` | 20 | `src/07_scaling/controlled_scaling_robust.py` |
| `inner/<species>/split_<k>/validation_best.csv` | 20 | same |
| `inner/<species>/split_<k>/config.json` | 20 | same |
| `inner/<species>/split_<k>/scaling_factors.csv` | 20 | same |
| `inner/<species>/split_<k>/implementation_checks.csv` | 20 | same |
| `frozen_manifest.json` | 1 | freezing step before the outer evaluation |

These are the inner-stage numbers behind Table S2 and the α values later frozen for
Table 6 / Table S3. `frozen_manifest.json` lists the SHA256 of the 100 per-group
records above — **every one of them is present in this folder**, so the manifest can
be verified without asking for anything else. The producing script is deliberately
not hashed: it received path-bootstrap edits for public release, and the freeze
constrains the selected parameters and validation records, not the script bytes.

## Figure source data (`figures/source_data/`)

| File | Figure |
| --- | --- |
| `four_species_spectrum_source.csv` | Fig. 1 |
| `main_outer_plot_data.csv` | Fig. 2 |
| `band_outer_plot_data.csv` | Fig. 3 |
| `fixed_k64_plot_data.csv` | Fig. 4 |
| `paired_delta_plot_data.csv`, `top_zoom_source_data.csv` | Fig. 5, Fig. S1 |

Each plotting script writes the CSV it drew from, so every panel can be rebuilt
without re-running the models.

## What is still an external asset

| Asset | Size | Why |
| --- | --- | --- |
| `embeddings.zip` (4 × `embeddings.npy`) | 66 MB | regenerable, too large for git history |
| `predictions.zip` (61 per-split prediction files) | 7.8 MB | per-sample predictions for every outer run |

Both are provided as assets of the `v1.0.0` release; `predictions.zip` contains the
per-sample outputs of the same runs that the summary tables archive.
