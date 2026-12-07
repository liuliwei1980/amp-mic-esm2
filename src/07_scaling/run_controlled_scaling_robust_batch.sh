#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORK="${AMP_MIC_WORK:-$REPO_ROOT/AMP_MIC_ESM2_final}"
cd "$WORK"

for species in EC SA PA KP; do
  for split in 0 1 2 3 4; do
    result="controlled_scaling_robust_v1/$species/split_$split/validation_best.csv"

    if [ -f "$result" ]; then
      echo "跳过已有稳健结果：$species split $split"
      continue
    fi

    echo "开始稳健版：$species split $split，时间：$(date)"
    python -u "$SCRIPT_DIR/controlled_scaling_robust.py" \
      --species "$species" --split "$split"
  done
done

echo "全部稳健版实验完成，时间：$(date)"
