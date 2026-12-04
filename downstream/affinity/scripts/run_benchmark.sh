#!/usr/bin/env bash
# NA-EGNN affinity benchmark (CASF held-out; splits in affinity/data/splits/).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
AFFINITY="$ROOT/downstream/affinity"
CKPT="${1:?用法: run_benchmark.sh /path/to/na_egnn.ckpt}"
PYTHON="${PYTHON:-python}"
RDKIT_PY="${RDKIT_PY:-python}"
DEVICE="${DEVICE:-cuda}"
LOG="$AFFINITY/results/run_benchmark.log"

mkdir -p "$AFFINITY/results"
exec > >(tee -a "$LOG") 2>&1

echo "[$(date)] Starting affinity benchmark"
echo "Checkpoint: $CKPT"
echo "Python: $PYTHON | RDKit worker: $RDKIT_PY | Device: $DEVICE"

"$PYTHON" "$AFFINITY/scripts/build_splits.py"

if [[ ! -f "$AFFINITY/data/ligand_morgan2048.json" ]]; then
  echo "Precomputing Morgan fingerprints..."
  "$PYTHON" "$AFFINITY/scripts/precompute_ligand_fps.py" --rdkit-python "$RDKIT_PY"
fi

for SPLIT in train_no_casf valid_no_casf casf2016_core; do
  echo "Extracting features: $SPLIT"
  "$PYTHON" "$AFFINITY/scripts/extract_features.py" \
    --ckpt-path "$CKPT" \
    --split "$SPLIT" \
    --batch-size 4 \
    --device "$DEVICE"
done

"$PYTHON" "$AFFINITY/scripts/train_affinity_paper.py" \
  --feature-dir "$AFFINITY/features" \
  --output-dir "$AFFINITY/results"

echo "[$(date)] Done. Paper protocol: $AFFINITY/results/affinity_paper_summary.csv"
echo "Optional ablations (MLP modes): train_affinity.py --feature-dir $AFFINITY/features"
