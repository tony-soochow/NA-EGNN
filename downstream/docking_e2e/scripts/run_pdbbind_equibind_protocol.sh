#!/usr/bin/env bash
# PDBbind EquiBind time split: fine-tune docking head on frozen NA-EGNN backbone.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PY="${PYTHON:-python}"
PRE="${1:?用法: $0 /path/to/binding_site.ckpt}"
OUT="${2:-$REPO/downstream/docking_e2e/runs/pdbbind_equibind_$(date +%Y%m%d_%H%M%S)}"
RESULTS="$REPO/downstream/docking_e2e/results/pdbbind_equibind"

mkdir -p "$OUT/logs" "$RESULTS/logs"

"$PY" "$REPO/downstream/docking_e2e/scripts/train.py" \
  --pretrained-ckpt "$PRE" \
  --output-dir "$OUT" \
  --train-split pdbbind_equibind_train \
  --valid-split pdbbind_equibind_valid \
  --batch-size 1 \
  --max-epochs 100 \
  --lr 1e-4 \
  --backbone-lr 1e-5 \
  --pocket-weight 0.0 \
  --num-workers 0 \
  2>&1 | tee "$OUT/logs/train.log"

CKPT=$(find "$OUT/checkpoints" -name "*.ckpt" -type f 2>/dev/null | while read -r f; do
  loss=$(basename "$f" | sed -n 's/.*loss=\([0-9.]*\).*/\1/p')
  echo "$loss $f"
done | sort -n | head -1 | cut -d' ' -f2-)
[[ -n "${CKPT:-}" ]] || { echo "未找到 checkpoint: $OUT/checkpoints"; exit 1; }

"$PY" "$REPO/downstream/docking_e2e/scripts/eval.py" \
  --ckpt "$CKPT" --pretrained-ckpt "$PRE" \
  --dataset pdbbind_equibind_test \
  --output-dir "$RESULTS" \
  2>&1 | tee "$RESULTS/logs/test_e2e.log"