# Data

This folder holds **provenance**, the **feature index**, and — if you fetch them —
the frozen inputs. The six benchmark JSON files are third-party data and are not
tracked in git; see the licensing note at the end.

| Path | Tracked | What it is |
|---|---|---|
| `manifest.json` | yes | Upstream repository id, pinned revision, SHA-256 of the six snapshot files. |
| `environment.json` | yes | Python and package versions of the machine that produced the results. |
| `feature_index/<species>/sequences.json` | yes | Row → sequence index of the ESM-2 cache; `embedding_row` in the sample lists points here. |
| `dbaasp.json` | no | Full DBAASP peptide table (18,033 records) used to build the per-species candidate pools. |
| `benchmark_split_0.json` … `_4.json` | no | The five QMAP benchmark outer splits, ~3.4–3.8 k records each. |

## Fetching the snapshot

```bash
python tools/fetch_qmap_snapshot.py        # downloads into data/ and checks SHA-256
```

The tool reads `manifest.json`, downloads

```
https://huggingface.co/datasets/anthol42/qmap_benchmark_2025/resolve/cf5ff24f.../<file>
```

and compares every file against its recorded hash. No third-party packages are
needed. `src/01_splits/export_splits.py` prefers `data/` when the files are
present and otherwise falls back to a Hugging Face cache:

```bash
export HF_HOME=$PWD/huggingface_cache
huggingface-cli download anthol42/qmap_benchmark_2025 \
  --repo-type dataset --revision cf5ff24fd963f293ff4bc24e5933b411bec1bf33
```

## Record format

Both files are JSON arrays of objects; a record looks like

```json
{"id": 15213, "sequence": "LTQINTTLLDLTYEMLSLQQVVKALNESYIDLKEL", "smiles": ["..."], "mic": ...}
```

## Licensing note

The MIT licence of this repository covers the code (`src/`, `config/`, `tools/`,
`run_all.sh`), not the data.

* `dbaasp.json` is a redistribution of **DBAASP** content. Its terms of use are
  set by the DBAASP authors; do not mirror the file publicly without checking
  them. Cite Pirtskhalava et al., *Nucleic Acids Research* 2021 (ref. [3]).
* `benchmark_split_*.json` come from the **QMAP** benchmark dataset on Hugging
  Face under that dataset's own licence. Cite Lavertu, Corbeil & Germain,
  *Scientific Reports* 2026 (ref. [12]) and check the dataset card before
  mirroring.
* ESM-2 weights (`facebook/esm2_t33_650M_UR50D`) are downloaded by `transformers`
  under the model card's licence.

If you keep a local copy of the six files for an offline run, `.gitignore`
already prevents `data/*.json` from being committed except `manifest.json` and
`environment.json`.

## What is *not* here

The frozen ESM-2 embeddings (`embeddings.npy`, ~64 MB for four species) are not
tracked in git. Regenerate them with `src/02_embed/cache_embeddings.py`, or take
`embeddings.zip` from the release page.
