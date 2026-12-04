#!/usr/bin/env bash
# Alias → fair PDBbind EquiBind-split eval
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
exec bash "$REPO/downstream/docking_e2e/scripts/post_train_pdbbind_eval.sh" "$@"
