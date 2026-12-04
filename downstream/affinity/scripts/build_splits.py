#!/usr/bin/env python3
"""Build affinity splits for paper evaluation (CASF excluded from train/valid).

Protocol (standard in PDBbind/CASF literature):
  - Train / valid: PDBbind2020 official splits, **excluding CASF-2016 core PDB codes**
  - External test: CASF-2016 core set (285 complexes), never seen during training

We do NOT use ``test_ids_pdbbind2020`` for affinity evaluation because it
heavily overlaps with the training split (data leakage for this task).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

AFFINITY_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = AFFINITY_ROOT.parents[1]
sys.path.insert(0, str(AFFINITY_ROOT / "src"))


def load_ids(path: Path) -> list[str]:
    return [line.strip().lower() for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    pdb_root = REPO_ROOT / "data/data/pdbbind2020/splits"
    from labels import resolve_casf_core_ids

    out_dir = AFFINITY_ROOT / "data/splits"
    out_dir.mkdir(parents=True, exist_ok=True)

    casf = set(resolve_casf_core_ids(REPO_ROOT))

    train = load_ids(pdb_root / "train_ids_pdbbind2020")
    valid = load_ids(pdb_root / "valid_ids_pdbbind2020")
    test_ids = load_ids(pdb_root / "test_ids_pdbbind2020")

    train_no_casf = [x for x in train if x not in casf]
    valid_no_casf = [x for x in valid if x not in casf]
    casf_ids = sorted(casf)

    for name, ids in [
        ("train_no_casf", train_no_casf),
        ("valid_no_casf", valid_no_casf),
        ("casf2016_core", casf_ids),
    ]:
        (out_dir / name).write_text("\n".join(ids) + "\n")

    report = {
        "casf_core_size": len(casf_ids),
        "train_original": len(train),
        "train_no_casf": len(train_no_casf),
        "train_casf_removed": len(train) - len(train_no_casf),
        "valid_original": len(valid),
        "valid_no_casf": len(valid_no_casf),
        "valid_casf_removed": len(valid) - len(valid_no_casf),
        "pdbbind_test_ids": len(test_ids),
        "train_test_overlap": len(set(train) & set(test_ids)),
        "note": (
            "pdbbind2020 test split overlaps heavily with train; "
            "affinity external test uses CASF-2016 core only."
        ),
    }
    (out_dir / "split_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"Wrote splits to {out_dir}")


if __name__ == "__main__":
    main()
