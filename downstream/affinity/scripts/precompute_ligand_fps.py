#!/usr/bin/env python3
"""Precompute Morgan fingerprints with a standalone RDKit interpreter.

Ligand fingerprints can be computed in a separate interpreter via ``--rdkit-python``
(default: current ``sys.executable``).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

AFFINITY_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = AFFINITY_ROOT.parents[1]
sys.path.insert(0, str(AFFINITY_ROOT / "src"))

from labels import build_manifest, load_pdbbind_labels  # noqa: E402

RDKIT_WORKER = r"""
import json, sys
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AllChem
import numpy as np

manifest = json.loads(Path(sys.argv[1]).read_text())
out = Path(sys.argv[2])
n_bits = int(sys.argv[3])
records = []
for item in manifest:
    lig = Path(item["ligand_path"])
    arr = np.zeros(n_bits, dtype=np.float32)
    mol = Chem.MolFromPDBFile(str(lig), removeHs=False, sanitize=False)
    ok = False
    if mol is not None:
        try:
            Chem.SanitizeMol(mol)
            ok = True
        except Exception:
            try:
                Chem.SanitizeMol(
                    mol,
                    sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL
                    ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES,
                )
                ok = True
            except Exception:
                ok = False
    if ok:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=n_bits)
        for idx in fp.GetOnBits():
            arr[idx] = 1.0
    records.append({"pdb_code": item["pdb_code"], "ligand_fp": arr.tolist()})
out.write_text(json.dumps(records))
print(len(records))
"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", default=str(REPO_ROOT / "data/data/pdbbind2020"))
    p.add_argument("--labels-csv", default=str(AFFINITY_ROOT / "data/pdbbind_labels.csv"))
    p.add_argument("--output", default=str(AFFINITY_ROOT / "data/ligand_morgan2048.json"))
    p.add_argument(
        "--rdkit-python",
        default=sys.executable,
        help="Python with RDKit (default: current interpreter)",
    )
    p.add_argument("--n-bits", type=int, default=2048)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    labels = load_pdbbind_labels(Path(args.labels_csv))
    manifest = build_manifest(Path(args.data_root) / "raw", labels, split_ids=None)

    tmp_manifest = AFFINITY_ROOT / "data/_ligand_manifest.json"
    tmp_manifest.write_text(json.dumps(manifest))

    cmd = [
        args.rdkit_python,
        "-c",
        RDKIT_WORKER,
        str(tmp_manifest),
        args.output,
        str(args.n_bits),
    ]
    print("Running RDKit worker:", args.rdkit_python)
    subprocess.run(cmd, check=True)
    tmp_manifest.unlink(missing_ok=True)
    print(f"Saved ligand fingerprints to {args.output}")


if __name__ == "__main__":
    main()
