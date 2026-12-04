"""Affinity label loading for PDBbind and CASF-2016."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, List, Set


def load_pdbbind_labels(labels_csv: Path) -> Dict[str, float]:
    """Return ``pdb_code.lower() -> log affinity (pKd/pKi/pIC50)``."""
    labels: Dict[str, float] = {}
    with labels_csv.open(newline="") as fh:
        for row in csv.DictReader(fh):
            code = row["pdb_code"].strip().lower()
            labels[code] = float(row["log_affinity_data"])
    return labels


def load_casf_core_ids(coreset_dat: Path) -> List[str]:
    """Parse CASF-2016 core set PDB codes."""
    ids: List[str] = []
    with coreset_dat.open() as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            ids.append(line.split()[0].lower())
    return ids


def load_split_ids(split_file: Path) -> List[str]:
    with split_file.open() as fh:
        return [line.strip().lower() for line in fh if line.strip()]


def resolve_casf_core_ids(repo_root: Path) -> List[str]:
    """CASF-2016 core PDB codes (paper downstream splits)."""
    candidates = (
        repo_root / "downstream" / "affinity" / "data" / "splits" / "casf2016_core",
        repo_root / "downstream" / "docking" / "splits" / "casf2016" / "coreset_ids.txt",
    )
    for path in candidates:
        if path.is_file():
            return load_split_ids(path)
    raise FileNotFoundError(
        "CASF core list not found. Expected "
        "downstream/docking/splits/casf2016/coreset_ids.txt or "
        "downstream/affinity/data/splits/casf2016_core (run build_splits.py)."
    )


def folder_to_pdb_code(folder_name: str) -> str:
    """Map ``6r1aA`` style folder names to 4-char PDB codes."""
    return folder_name[:4].lower()


def resolve_label(folder_name: str, labels: Dict[str, float]) -> float | None:
    code = folder_to_pdb_code(folder_name)
    return labels.get(code)


def build_manifest(
    raw_root: Path,
    labels: Dict[str, float],
    split_ids: Iterable[str] | None = None,
) -> List[dict]:
    """Build sample manifest entries with folder, pdb code, and label."""
    allowed: Set[str] | None
    if split_ids is None:
        allowed = None
    else:
        allowed = {s.lower() for s in split_ids}

    manifest: List[dict] = []
    for folder in sorted(p.name for p in raw_root.iterdir() if p.is_dir()):
        code = folder_to_pdb_code(folder)
        if allowed is not None and code not in allowed:
            continue
        label = labels.get(code)
        if label is None:
            continue
        ligand = raw_root / folder / "ligand_0.pdb"
        if not ligand.is_file():
            continue
        manifest.append(
            {
                "folder_id": folder,
                "pdb_code": code,
                "label": label,
                "ligand_path": str(ligand),
            }
        )
    return manifest
