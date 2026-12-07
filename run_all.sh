#!/usr/bin/env bash
# End-to-end reproduction of every experiment in the manuscript.
#
#   bash run_all.sh                 # everything
#   bash run_all.sh 3 4             # only steps 3 and 4
#   AMP_MIC_WORK=/data/run bash run_all.sh
#
# Every step is skipped when its output already exists, so an interrupted run can
# simply be restarted; delete the corresponding folder under $AMP_MIC_WORK to
# force a recomputation.  Requires a CUDA GPU for step 1 only; every later step
# is CPU-bound.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
SPECIES=(EC SA PA KP)
SPLITS=(0 1 2 3 4)
BASE="${AMP_MIC_BASE:-$PWD}"
WORK="${AMP_MIC_WORK:-$BASE/AMP_MIC_ESM2_final}"
STEPS=("$@")
if [ ${#STEPS[@]} -eq 0 ]; then STEPS=(1 2 3 4 5 6 7 8 9 10); fi
want() { for s in "${STEPS[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }
say() { echo; echo "=============== $* ==============="; echo; }
have() { [ -f "$1" ]; }  # presence is enough: each script writes its marker last

# loops <script> <output marker under $WORK, with {sp} and {k}> [extra args...]
# Runs the script for all 20 species/split pairs, skipping the ones whose marker
# file already exists.
loops() {
  local script="$1" marker="$2"; shift 2
  local sp k m
  for sp in "${SPECIES[@]}"; do
    for k in "${SPLITS[@]}"; do
      m="${marker//\{sp\}/$sp}"; m="${m//\{k\}/$k}"
      if have "$WORK/$m"; then
        echo "--- $sp split $k  (skip: $m exists)"
        continue
      fi
      echo "--- $sp split $k"
      python "$script" --species "$sp" --split "$k" "$@"
    done
  done
}

cache_of() {  # embedding cache path for a species
  case "$1" in
    EC) echo "$BASE/Linear_experiments/cache/embeddings.npy" ;;
    SA) echo "$BASE/SA_experiments/cache/embeddings.npy" ;;
    PA) echo "$BASE/PA_experiments/cache/embeddings.npy" ;;
    KP) echo "$BASE/KP_experiments/cache/embeddings.npy" ;;
  esac
}

if want 1; then
  say "Step 1/10  ESM-2 embedding cache (GPU)"
  for sp in "${SPECIES[@]}"; do
    if have "$(cache_of "$sp")"; then
      echo "--- $sp  (skip: cache exists)"
    else
      echo "--- $sp"
      python src/02_embed/cache_embeddings.py --species "$sp"
    fi
  done
fi

if want 2; then
  say "Step 2/10  outer splits + inner validation split"
  if have "$WORK/splits/manifest.json"; then
    echo "--- outer splits (skip: manifest exists)"
  else
    python src/01_splits/export_splits.py
  fi
  loops src/01_splits/build_inner_split.py "inner_splits/{sp}/split_{k}/summary.json"
fi

if want 3; then
  say "Step 3/10  hyperparameter selection on inner validation"
  loops src/03_probe/tune_validation.py "tuning_v2/{sp}/split_{k}/selected_parameters.csv"
fi

if want 4; then
  say "Step 4/10  outer-test evaluation of the selected models (Table 3)"
  loops src/03_probe/evaluate_selected.py "test_results/{sp}/split_{k}/metrics.csv"
fi

if want 5; then
  say "Step 5/10  variance spectra (Table 2, Fig. 1)"
  loops src/04_spectrum/information_spectrum_all.py \
        "information_spectrum/{sp}/split_{k}/pc_information_spectrum.csv"
  python src/10_figures/plot_four_species_spectrum.py
fi

if want 6; then
  say "Step 6/10  spectral-band prediction (Table 4, Fig. 3)"
  loops src/05_bands/band_prediction_all.py "band_prediction/{sp}/split_{k}/validation_best.csv"
  loops src/05_bands/evaluate_bands.py "band_test_results/{sp}/split_{k}/metrics.csv"
  python src/10_figures/plot_band_outer.py
fi

if want 7; then
  say "Step 7/10  fixed k = 64 paired comparison (Table 5, Fig. 4)"
  loops src/06_fixed_k64/paired_fixed_k64.py "paired_analysis/{sp}/split_{k}/paired_deltas.csv"
  python src/10_figures/plot_fixed_k64.py
fi

if want 8; then
  say "Step 8/10  controlled scaling (Table 6, S2, S3, Fig. 5, S1)"
  loops src/07_scaling/controlled_scaling_robust.py \
        "controlled_scaling_robust_v1/{sp}/split_{k}/validation_best.csv"
  bash src/07_scaling/run_controlled_outer_batch.sh   # skips finished splits itself
  python src/07_scaling/summarize_controlled_outer.py
  python src/10_figures/plot_controlled_outer.py
  python src/10_figures/plot_controlled_outer_top.py
fi

if want 9; then
  say "Step 9/10  baselines and matched Top/Tail branches (Tables S6-S8)"
  loops src/08_baselines/aa_baseline.py "aa_baseline_v1/{sp}/split_{k}/metrics.csv"
  python src/08_baselines/summarize_aa.py
  loops src/06_fixed_k64/fixed_alpha_k64.py "fixed_alpha_k64_v1/{sp}/split_{k}/paired_deltas.csv"
  loops src/09_top_tail/matched_top_tail.py "matched_top_tail_v1/{sp}/split_{k}/validation_best.csv"
  loops src/09_top_tail/evaluate_matched_top_tail_outer.py \
        "matched_top_tail_outer_v1/{sp}/split_{k}/metrics.csv"
  python src/09_top_tail/sequence_similarity_audit.py
fi

if want 10; then
  say "Step 10/10  remaining figures and table checks"
  python src/10_figures/plot_main_outer.py
  python src/99_tables/rebuild_table3.py
  python src/99_tables/rebuild_table_S9.py
fi

say "All requested steps finished."
