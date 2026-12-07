#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORK="${AMP_MIC_WORK:-$REPO_ROOT/AMP_MIC_ESM2_final}"
cd "$WORK"

for species in EC SA PA KP; do
  for split in 0 1 2 3 4; do
    folder="controlled_outer_v1/$species/split_$split"

    if [ -f "$folder/metrics.csv" ] &&
       [ -f "$folder/predictions.csv" ] &&
       [ -f "$folder/provenance.json" ]; then
      echo "跳过已有结果：$species split $split"
      continue
    fi

    echo "开始：$species split $split，时间：$(date)"
    python -u "$SCRIPT_DIR/evaluate_controlled_outer.py" \
      --species "$species" --split "$split"
  done
done

echo "全部外层评估完成，时间：$(date)"
