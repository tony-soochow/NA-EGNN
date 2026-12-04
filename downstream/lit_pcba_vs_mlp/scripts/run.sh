#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "${PROJECT_ROOT}/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
: "${CKPT:?设置环境变量 CKPT=主任务 checkpoint 路径}"
TARGETS="$(grep -v '^#' "${PROJECT_ROOT}/data/targets_all.txt" | paste -sd, -)"

"${PYTHON}" "${PROJECT_ROOT}/scripts/extract_protein_features.py" \
  --ckpt "${CKPT}" \
  --targets "${TARGETS}"

for split in train val; do
  "${PYTHON}" "${PROJECT_ROOT}/scripts/precompute_lit_pcba_fps.py" \
    --targets "${TARGETS}" \
    --split "${split}"
done

"${PYTHON}" "${PROJECT_ROOT}/scripts/train_lit_pcba_vs_mlp.py" \
  --targets "${TARGETS}" \
  --protocol per_target