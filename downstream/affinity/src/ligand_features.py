"""Ligand descriptors for affinity regression."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Iterable

import numpy as np


def _pdb_atom_fingerprint(ligand_pdb: Path, n_bits: int = 2048) -> np.ndarray:
    """Fallback fingerprint from ligand PDB heavy-atom records."""
    tokens: list[str] = []
    with ligand_pdb.open() as fh:
        for line in fh:
            if not (line.startswith("HETATM") or line.startswith("ATOM")):
                continue
            element = line[76:78].strip() or line[12:16].strip()[:1]
            if element and element.upper() != "H":
                tokens.append(element.upper())
    fp = np.zeros(n_bits, dtype=np.float32)
    if not tokens:
        return fp
    for idx, token in enumerate(tokens):
        digest = hashlib.md5(f"{token}:{idx}".encode()).hexdigest()
        fp[int(digest, 16) % n_bits] = 1.0
    pair_text = ",".join(tokens)
    digest = hashlib.md5(pair_text.encode()).hexdigest()
    fp[int(digest, 16) % n_bits] = 1.0
    return fp


_RDKIT_DISABLED = False


def _disable_rdkit() -> None:
    global _RDKIT_DISABLED
    _RDKIT_DISABLED = True


def _rdkit_morgan(ligand_pdb: Path, n_bits: int, radius: int) -> np.ndarray | None:
    if _RDKIT_DISABLED:
        return None
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except Exception:
        _disable_rdkit()
        return None

    try:
        mol = Chem.MolFromPDBFile(str(ligand_pdb), removeHs=False, sanitize=False)
        if mol is None:
            return None
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            Chem.SanitizeMol(
                mol,
                sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL
                ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES,
            )
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        arr = np.zeros((n_bits,), dtype=np.float32)
        for idx in fp.GetOnBits():
            arr[idx] = 1.0
        return arr
    except Exception:
        _disable_rdkit()
        return None


def morgan_fingerprint(ligand_pdb: Path, n_bits: int = 2048, radius: int = 2) -> np.ndarray:
    fp = _rdkit_morgan(ligand_pdb, n_bits=n_bits, radius=radius)
    if fp is not None:
        return fp
    return _pdb_atom_fingerprint(ligand_pdb, n_bits=n_bits)


def physchem_vector(ligand_pdb: Path) -> np.ndarray:
    """Simple physicochemical proxy from ligand PDB atom counts."""
    counts = {"C": 0, "N": 0, "O": 0, "S": 0, "OTHER": 0, "HEAVY": 0}
    with ligand_pdb.open() as fh:
        for line in fh:
            if not (line.startswith("HETATM") or line.startswith("ATOM")):
                continue
            element = (line[76:78].strip() or re.sub(r"[0-9].*", "", line[12:16].strip())).upper()
            if not element or element == "H":
                continue
            counts["HEAVY"] += 1
            if element in counts:
                counts[element] += 1
            else:
                counts["OTHER"] += 1
    return np.array(
        [
            counts["HEAVY"],
            counts["C"],
            counts["N"],
            counts["O"],
            counts["S"],
            counts["OTHER"],
        ],
        dtype=np.float32,
    )


def batch_ligand_features(
    ligand_paths: Iterable[Path],
    *,
    n_bits: int = 2048,
) -> np.ndarray:
    return np.stack(
        [morgan_fingerprint(Path(p), n_bits=n_bits) for p in ligand_paths],
        axis=0,
    )
