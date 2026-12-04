#!/usr/bin/env bash
# Re-run docking on ASTEX / Chen apo / CASF with all available pocket baselines.
set -euo pipefail

DOCKING_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "${DOCKING_ROOT}/../.." && pwd)"
PYTHON="${PYTHON:-python}"
OUT="${DOCKING_ROOT}/results/smina_three_ds"
LOG_DIR="${OUT}/logs"
if [ -z "${SMINA_BIN:-}" ]; then
  SMINA_BIN="$(command -v smina 2>/dev/null || true)"
  if [ -z "${SMINA_BIN}" ]; then
    echo "未找到 smina：请安装 smina 或设置环境变量 SMINA_BIN" >&2
    exit 1
  fi
fi
export SMINA_BIN

mkdir -p "${LOG_DIR}"

# Stage-1 pocket localization + Smina redocking (external baselines auto-skipped if absent).
# METHODS_PRESET=paper (default, Fig. 7) | extended (full baseline list) | or set METHODS=...
if [[ -z "${METHODS:-}" ]]; then
  case "${METHODS_PRESET:-paper}" in
    paper)
      METHODS="gt_oracle,naegnn_vn,fpocket,p2rank,blind_centroid"
      ;;
    extended)
      METHODS="gt_oracle,naegnn_vn,fpocket,p2rank,deepsite,sitehound,blind_centroid,cavity_density,global_blind,deepsurf,deeppocket,kalasanty,labind,swinsite,yuelpocket"
      ;;
    *)
      METHODS="${METHODS_PRESET}"
      ;;
  esac
fi
echo "Using METHODS=${METHODS}"

echo "[$(date)] Build CASF raw if needed"
"${PYTHON}" "${DOCKING_ROOT}/scripts/build_casf_raw_from_pdbbind.py" --repo-root "${REPO_ROOT}"

# 24 CPU: 12 parallel smina × 2 threads each ≈ full machine without thrashing
WORKERS="${WORKERS:-12}"
CPU_PER_JOB="${CPU_PER_JOB:-2}"

run_one() {
  local ds="$1"
  echo "[$(date)] === ${ds} (workers=${WORKERS}, cpu/job=${CPU_PER_JOB}) ==="
  "${PYTHON}" -u "${DOCKING_ROOT}/scripts/run_smina_benchmark.py" \
    --dataset "${ds}" \
    --output-dir "${OUT}" \
    --methods "${METHODS}" \
    --exhaustiveness 16 \
    --workers "${WORKERS}" \
    --cpu "${CPU_PER_JOB}" \
    > "${LOG_DIR}/${ds}.log" 2>&1
  echo "[$(date)] Finished ${ds}"
}

run_one astex
run_one chen_apo
run_one casf2016

"${PYTHON}" "${DOCKING_ROOT}/scripts/summarize_all_datasets.py" \
  --results-dir "${OUT}" \
  --datasets astex,chen_apo,casf2016 \
  > "${LOG_DIR}/summarize.log" 2>&1 || true

echo "[$(date)] ALL DONE -> ${OUT}"
echo THREE_DS_DOCKING_DONE
