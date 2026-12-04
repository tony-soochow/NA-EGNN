#!/usr/bin/env bash
# PDBbind EquiBind time split: fine-tune NA-EGNN e2e docking head (default entry).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
exec bash "$REPO/downstream/docking_e2e/scripts/run_pdbbind_equibind_protocol.sh" "$@"
