#!/usr/bin/env bash
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
RUN="${1:?用法: run_all_eval.sh RUN_DIR PRETRAINED_CKPT}"
CKPT="${2:?用法: run_all_eval.sh RUN_DIR PRETRAINED_CKPT}"
exec bash "$REPO/downstream/docking_e2e/scripts/post_train_pdbbind_eval.sh" "$RUN" "$CKPT"
