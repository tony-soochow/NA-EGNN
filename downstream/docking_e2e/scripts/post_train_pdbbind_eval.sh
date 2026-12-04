#!/usr/bin/env bash
# Eval EquiBind-split-trained ckpt on 363-complex PDBbind test.
set -euo pipefail

RUN_DIR="${1:?用法: post_train_pdbbind_eval.sh RUN_DIR PRETRAINED_CKPT}"
PRE="${2:?用法: post_train_pdbbind_eval.sh RUN_DIR PRETRAINED_CKPT}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PY="${PYTHON:-python}"
RESULTS="$REPO/downstream/docking_e2e/results/pdbbind_equibind"
mkdir -p "$RESULTS/logs"

CKPT=$(find "$RUN_DIR/checkpoints" -name "*.ckpt" -type f 2>/dev/null | while read -r f; do
  loss=$(basename "$f" | sed -n 's/.*loss=\([0-9.]*\).*/\1/p')
  echo "$loss $f"
done | sort -n | head -1 | cut -d' ' -f2-)
[[ -n "${CKPT:-}" ]] || { echo "no ckpt under $RUN_DIR"; exit 1; }
echo "Best ckpt: $CKPT"

"$PY" "$REPO/downstream/docking_e2e/scripts/eval.py" \
  --ckpt "$CKPT" --pretrained-ckpt "$PRE" \
  --dataset pdbbind_equibind_test \
  --output-dir "$RESULTS" \
  2>&1 | tee "$RESULTS/logs/test_e2e.log"
