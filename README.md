# Cross-species MIC prediction from frozen ESM-2 representations

Code and result archives for the manuscript on whether the **variance
concentration** of frozen protein-language-model embeddings translates into
**predictive performance** for antimicrobial-peptide MIC prediction across four
bacterial species (*E. coli*, *S. aureus*, *P. aeruginosa*, *K. pneumoniae*).

The study keeps the predictor deliberately linear (OLS / Ridge) and varies only
the representation: raw embeddings, PCA subspaces, PCA-whitened subspaces, and
"controlled scaling" branches that isolate how much of an apparent whitening gain
is explained by the number of retained directions.

> Every summary table in the manuscript is already in [`results/`](results/README.md).
> You do **not** need a GPU to check the numbers — see [Verifying the tables](#verifying-the-tables-without-a-gpu).

## Repository layout

The `src/` folders group code by topic, not by execution order; the pipeline
order is spelled out under [Reproducing the experiments](#reproducing-the-experiments).

```
config/paths.py          path resolution (no hard-coded absolute paths anywhere)
data/                    provenance manifest + feature index (snapshot fetched on demand)
docs/                    data inventory and checksums of the archived records
results/                 sample lists, tuning grids, per-split records, summaries
figures/                 manuscript figures (PDF + PNG) and their source-data CSV
src/
  01_splits/             outer split export, inner validation split          §2.1–2.2, Table S1
  02_embed/              ESM-2 mean-pooled embedding cache                   §2.3
  03_probe/              tuning, linear probing, diagnostics                 §2.4–2.5, Table 3/S4
  04_spectrum/           variance spectra, PC retention/deletion, whitening  §2.6, Table 2
  05_bands/              spectral-band prediction                            §3.3, Table 4
  06_fixed_k64/          fixed-dimension and fixed-α paired comparisons      §3.4/3.7, Table 5/S7
  07_scaling/            controlled scaling + matched-count branches         §2.7/3.5, Table 6/S2/S3
  08_baselines/          amino-acid composition baselines                    §3.6, Table S6
  09_top_tail/           matched Top-k/Tail-k and sequence-similarity audit  §3.8, Table S8
  10_figures/            one script per figure
  99_tables/             rebuild Table 3 and Table S9 / verify the data snapshot
.github/workflows/       runs the table checks on every push
```

## Installation

Python 3.12 is what the archived environment used (`data/environment.json`).

```bash
# clone the repository or unzip the release archive, then:
cd amp-mic-esm2
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121   # or your CUDA build
pip install -r requirements.txt
```

Then fetch the benchmark snapshot (third-party data, ~33 MB, not tracked in git;
the script checks all six SHA-256 against `data/manifest.json`):

```bash
python tools/fetch_qmap_snapshot.py
```

Two dependencies are worth a note:

* **`qmap-benchmark`** provides dataset loading and the BLOSUM45 homology filter.
  Pre-built wheels exist on PyPI for CPython 3.9–3.14, so no Rust toolchain is
  needed. To track upstream instead, `pip install -e` a clone of
  [QMAP](https://github.com/anthol42/QMAP).
* **`antho-utils`** is the QMAP authors' utility toolbox. The distribution name
  is `antho-utils` but the import name is `pyutils` (`Colors`, `progress`), which
  is what `main.py` and `generate_esm_embeddings.py` import.

## Where files are written

All scripts resolve paths through `config/paths.py`, driven by two environment
variables:

| Variable | Meaning | Default |
|---|---|---|
| `AMP_MIC_BASE` | holds `Linear_experiments/`, `SA_experiments/`, `PA_experiments/`, `KP_experiments/` and their `cache/` sub-folders | repository root |
| `AMP_MIC_WORK` | output root for splits, tuning grids, test results | `$AMP_MIC_BASE/AMP_MIC_ESM2_final` |

```bash
export AMP_MIC_BASE=/data/amp-mic          # optional
export AMP_MIC_WORK=/data/amp-mic/AMP_MIC_ESM2_final
```

Nothing else needs editing. Every path in `src/` is derived from these two
variables; no absolute path is left in the code.

## Reproducing the experiments

`run_all.sh` chains the whole thing. Each step below is independent, and both
`run_all.sh` and the per-split batch scripts skip work whose output already exists
(delete a folder to force a rerun).

**Step 1 — embeddings (GPU, network)**
```bash
for sp in EC SA PA KP; do python src/02_embed/cache_embeddings.py --species $sp; done
```
Reads the QMAP benchmark through the `qmap` package (downloads on first use),
embeds every distinct sequence with `facebook/esm2_t33_650M_UR50D` and mean-pools
the last hidden state. Takes a few minutes per species on a modern GPU.

**Step 2 — outer splits (§2.1–2.2, Table S1)**
```bash
python src/01_splits/export_splits.py
for sp in EC SA PA KP; do for k in 0 1 2 3 4; do
  python src/01_splits/build_inner_split.py --species $sp --split $k; done; done
```
`export_splits.py` reads the snapshot from `data/` (run
`tools/fetch_qmap_snapshot.py` first; it falls back to the HuggingFace cache if
`data/dbaasp.json` is absent) and writes the homology-filtered train/test lists
plus a SHA-256 manifest under `$AMP_MIC_WORK/splits`.

**Step 3 — hyperparameter selection (§2.5, Table S4)**
```bash
for sp in EC SA PA KP; do for k in 0 1 2 3 4; do
  python src/03_probe/tune_validation.py --species $sp --split $k; done; done
```
k ∈ {16, 32, 64, 128, 256, 512, 768} capped at `min(n_inner_train − 1, 1280)`;
α from a 13-point log grid over 10⁻⁶–10⁶; selected by inner-validation RMSE,
ties broken towards smaller k and then smaller α.

**Step 4 — outer-test evaluation (Table 3)**
```bash
for sp in EC SA PA KP; do for k in 0 1 2 3 4; do
  python src/03_probe/evaluate_selected.py --species $sp --split $k; done; done
```
Refits the selected configuration on the full outer-training CSV before
predicting the outer test CSV; the outer boundary never moves.

**Step 5 — variance spectra (Table 2, Fig. 1)**
```bash
for sp in EC SA PA KP; do for k in 0 1 2 3 4; do
  python src/04_spectrum/information_spectrum_all.py --species $sp --split $k; done; done
python src/10_figures/plot_four_species_spectrum.py
```

**Step 6 — spectral bands (Table 4, Fig. 3)**
```bash
for sp in EC SA PA KP; do for k in 0 1 2 3 4; do
  python src/05_bands/band_prediction_all.py --species $sp --split $k
  python src/05_bands/evaluate_bands.py --species $sp --split $k; done; done
python src/10_figures/plot_band_outer.py
```

**Step 7 — fixed dimension k = 64 (Table 5, Fig. 4)**
```bash
for sp in EC SA PA KP; do for k in 0 1 2 3 4; do
  python src/06_fixed_k64/paired_fixed_k64.py --species $sp --split $k; done; done
python src/10_figures/plot_fixed_k64.py
```

**Step 8 — controlled scaling (Table 6, S2, S3, Fig. 5, S1)**
```bash
for sp in EC SA PA KP; do for k in 0 1 2 3 4; do
  python src/07_scaling/controlled_scaling_robust.py --species $sp --split $k; done; done
bash src/07_scaling/run_controlled_outer_batch.sh
python src/07_scaling/summarize_controlled_outer.py
python src/10_figures/plot_controlled_outer.py && python src/10_figures/plot_controlled_outer_top.py
```

**Step 9 — baselines and matched branches (Tables S6–S8)**
```bash
for sp in EC SA PA KP; do for k in 0 1 2 3 4; do
  python src/08_baselines/aa_baseline.py --species $sp --split $k; done; done
python src/08_baselines/summarize_aa.py
for sp in EC SA PA KP; do for k in 0 1 2 3 4; do
  python src/06_fixed_k64/fixed_alpha_k64.py --species $sp --split $k
  python src/09_top_tail/matched_top_tail.py --species $sp --split $k
  python src/09_top_tail/evaluate_matched_top_tail_outer.py --species $sp --split $k; done; done
python src/09_top_tail/sequence_similarity_audit.py
```

**Step 10 — remaining figures**
```bash
python src/10_figures/plot_main_outer.py
```

## Verifying the tables without a GPU

`results/` contains the verbatim outputs of every step above: 40 outer sample
lists (20 species/split groups × train and test), the inner tuning grids, the 20
per-split `metrics.csv` files behind Table 3 with the matching `parameter_source.json`
provenance records, the controlled-scaling validation records, and the per-split
records that Tables S9A/S9B summarise. Three stdlib-only checks cover the whole
archive:

```bash
python src/99_tables/verify_data.py        # snapshot matches data/manifest.json (skipped if not fetched)
python src/99_tables/rebuild_table3.py     # Table 3 is recomputed and compared
python src/99_tables/rebuild_table_S9.py   # Tables S9A/S9B are recomputed and compared
```

Each script recomputes mean ± SD (`ddof=1`) per species and method from the
per-split records, prints the values next to those in the manuscript, and exits
non-zero on any mismatch. All three run in CI on every push
(`.github/workflows/verify.yml`). `rebuild_table_S9.py --write` rewrites
`results/tables/Table_S9*.csv` from the records.

See [`results/README.md`](results/README.md) for the full table → file → script map.

## Figures

Both PDF (vector, for typesetting) and PNG versions are in [`figures/`](figures/).
Each one is regenerated by the script named under it.

<table>
<tr>
<td align="center" width="50%"><b>Fig. 1</b> — eigenvalue spectra, four species<br>
<img src="figures/four_species_spectrum.png" width="330"><br>
<sub><code>src/10_figures/plot_four_species_spectrum.py</code></sub></td>
<td align="center" width="50%"><b>Fig. 2</b> — outer-test R² and RMSE<br>
<img src="figures/main_outer_performance.png" width="330"><br>
<sub><code>src/10_figures/plot_main_outer.py</code></sub></td>
</tr>
<tr>
<td align="center"><b>Fig. 3</b> — prediction from component subspaces<br>
<img src="figures/band_outer_ridge.png" width="330"><br>
<sub><code>src/10_figures/plot_band_outer.py</code></sub></td>
<td align="center"><b>Fig. 4</b> — paired whitening comparison, k = 64<br>
<img src="figures/fixed_k64_paired_delta.png" width="330"><br>
<sub><code>src/10_figures/plot_fixed_k64.py</code></sub></td>
</tr>
<tr>
<td align="center"><b>Fig. 5</b> — paired outer-test differences<br>
<img src="figures/controlled_outer_paired_delta_r2.png" width="330"><br>
<sub><code>src/10_figures/plot_controlled_outer.py</code></sub></td>
<td align="center"><b>Fig. S1</b> — zoom on the small differences<br>
<img src="figures/controlled_outer_top_zoom.png" width="330"><br>
<sub><code>src/10_figures/plot_controlled_outer_top.py</code></sub></td>
</tr>
</table>

## Notes and caveats

* **Standard deviations are sample SDs** (`ddof=1`), as stated in §2.8. NumPy's
  `np.std` defaults to `ddof=0` and will be ~12 % smaller at n = 5.
* `ZCA_truncated` and `PCA_whiten` are numerically identical in the archived
  results; the equivalence check is kept in `results/main/all_zca_checks.csv`.
* **Frozen parameters and provenance.** The frozen parameter file for each of the
  20 groups is `results/main/tuning/<species>/split_<k>/selected_parameters.csv`.
  It was frozen on 2026-10-24, before any outer evaluation, and the outer fits only
  read its `k` and `alpha` columns. Each group also ships
  `results/main/raw/<species>/split_<k>/parameter_source.json`, which records the
  SHA-256 of that file together with `test_used_for_selection: false`, so record and
  selection can be tied together without trusting the prose.
  `results/scaling/frozen_manifest.json` does the same for the 20 controlled-scaling
  groups, and every file it hashes is present under `results/scaling/inner/`.
* **Prototype scripts.** `src/03_probe/main.py`, `src/04_spectrum/{validation_selection,
  pc_retention_experiment, pc_deletion_experiment, whitening_experiment,
  ridge_whitening_experiment, spectrum_analysis, make_figures}.py` are the early
  exploration scripts, kept for provenance only. Their outputs are **not** reported
  in the manuscript: `validation_selection.py` in particular uses
  `sklearn.model_selection.train_test_split` (random 80/20 inner split), whereas
  every number in the paper comes from the QMAP homology-aware inner split in
  `src/01_splits/build_inner_split.py` (`qmap.toolkit.train_test_split` followed by
  `get_train_mask`). The paper's pipeline is Steps 1–4 plus the named supplements.
* See [`docs/DATA_INVENTORY.md`](docs/DATA_INVENTORY.md) for the newline-delimited
  inventory of every archived record and `docs/ADDED_FILES.sha256` for checksums.
* **Not tracked here, but not lost.** Two families of large regenerable files are
  kept out of git and shipped as release assets instead:

  | Asset | Contents | Size | Regenerated by |
  |---|---|---|---|
  | `predictions.zip` | 61 per-split `predictions.csv` files | 7.8 MB | Step 4 |
  | `embeddings.zip` | 4 mean-pooled ESM-2 `.npy` matrices | 66 MB | Step 1 |

  If the release assets are missing, run the corresponding step — both are
  deterministic given the frozen data in `data/`.
* **Data are not redistributed.** `data/` ships only `manifest.json`,
  `environment.json` and the feature index; `dbaasp.json` and the five
  `benchmark_split_*.json` are third-party (DBAASP / QMAP) and are fetched by
  `tools/fetch_qmap_snapshot.py`, which verifies their SHA-256. Cite DBAASP and
  QMAP and check their terms before mirroring anything — see
  [`data/README.md`](data/README.md).

## Citation

```bibtex
@article{amp_mic_esm2_2026,
  title   = {Representation Anisotropy and Linear Predictability Across
             Principal Component Subspaces in ESM-2 for Antimicrobial Peptide
             MIC Regression},
  author  = {The AMP-MIC-ESM2 authors},
  journal = {Manuscript in preparation},
  year    = {2026}
}
```


If you use the dataset or the homology filtering, please also cite QMAP and
DBAASP (references [12] and [3] in the manuscript).

## License

MIT for this code (see [LICENSE](LICENSE)). The QMAP benchmark and the underlying
DBAASP measurements keep their own terms.
