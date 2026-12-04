#!/usr/bin/env bash
set -euo pipefail

# Repository root (parent of scripts/)
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DATA_ROOT="$REPO_ROOT/data/data"
SCRIPTS="$REPO_ROOT/scripts"

# Use na_egnn conda env by default. If already activated, set: export NA_EGNN_USE_CONDA_RUN=0
run_py() {
  if [ "${NA_EGNN_USE_CONDA_RUN:-1}" = "1" ]; then
    conda run -n na_egnn --no-capture-output python "$@"
  else
    python "$@"
  fi
}

for folder in "$DATA_ROOT"/*; do
    [ -d "$folder" ] || continue
    # Zenodo layout: complexes live under <dataset>/raw/
    if [ -d "$folder/raw" ]; then
        TARGET="$folder/raw"
    else
        TARGET="$folder"
    fi
    echo "====== Processing: $TARGET ======"
    # ESM: model loads once per dataset (see generate_esm_embeddings.py). -b is only chunk
    # size for tqdm/GC; forward is still one protein at a time. 24GB VRAM: 32–128 is fine.
    # Override: export ESM_BATCH_SIZE=64
    ESM_BATCH_SIZE="${ESM_BATCH_SIZE:-32}"
    # Resume: skip folders that already have embeddings.npz (set ESM_SKIP_EXISTING=0 to force redo)
    SKIP=(--skip-existing)
    if [ "${ESM_SKIP_EXISTING:-1}" = "0" ]; then
        SKIP=(--no-skip-existing)
    fi
    run_py "$SCRIPTS/generate_esm_embeddings.py" -p "$TARGET" -j 1 -b "$ESM_BATCH_SIZE" -d auto -o npz "${SKIP[@]}"
    run_py "$SCRIPTS/extract_binding_info.py" -p "$TARGET" -j "$(nproc)" -t 4.0 -b processes
done

echo "All folders processed."
