"""Ligand fingerprints from DUD-E mol2 files."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def _obabel_bin() -> Path:
    env = os.environ.get("OBABEL_BIN")
    if env and Path(env).is_file():
        return Path(env)
    w = shutil.which("obabel")
    return Path(w) if w else Path("/usr/bin/obabel")


def _hash_fp_from_mol2_atoms(mol2_path: Path, n_bits: int = 2048) -> np.ndarray:
    fp = np.zeros(n_bits, dtype=np.float32)
    in_atom = False
    tokens: list[str] = []
    for line in mol2_path.read_text(errors="replace").splitlines():
        if line.startswith("@<TRIPOS>ATOM"):
            in_atom = True
            continue
        if line.startswith("@<TRIPOS>") and not line.startswith("@<TRIPOS>ATOM"):
            in_atom = False
            continue
        if not in_atom:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        sym = re.sub(r"[0-9].*", "", parts[1]).upper()[:2]
        if sym and sym != "H":
            tokens.append(sym)
    if not tokens:
        return fp
    for idx, tok in enumerate(tokens):
        h = hashlib.md5(f"{tok}:{idx}".encode()).hexdigest()
        fp[int(h, 16) % n_bits] = 1.0
    h = hashlib.md5(",".join(tokens).encode()).hexdigest()
    fp[int(h, 16) % n_bits] = 1.0
    return fp


_RDKIT_OK: bool | None = None


def _try_rdkit_morgan(mol2_path: Path, n_bits: int, radius: int) -> np.ndarray | None:
    global _RDKIT_OK
    if _RDKIT_OK is False:
        return None
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem

        mol = Chem.MolFromMol2File(str(mol2_path), removeHs=True, sanitize=False)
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
        bv = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        arr = np.zeros(n_bits, dtype=np.float32)
        for i in bv.GetOnBits():
            arr[i] = 1.0
        _RDKIT_OK = True
        return arr
    except Exception:
        _RDKIT_OK = False
        return None


def _obabel_morgan(mol2_path: Path, n_bits: int, obabel: Path) -> np.ndarray | None:
    if not obabel.is_file():
        return None
    with tempfile.TemporaryDirectory(prefix="vs_fp_") as tmp:
        out = Path(tmp) / "fp.txt"
        cmd = [
            str(obabel),
            str(mol2_path),
            "-ofpt",
            "-xfingerprint",
            "-xP",
            str(n_bits),
            "-O",
            str(out),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if proc.returncode != 0 or not out.is_file():
                return None
            text = out.read_text(errors="replace")
            bits = re.findall(r"\d+", text)
            arr = np.zeros(n_bits, dtype=np.float32)
            for b in bits:
                idx = int(b)
                if 0 <= idx < n_bits:
                    arr[idx] = 1.0
            if arr.sum() > 0:
                return arr
        except (OSError, subprocess.TimeoutExpired):
            return None
    return None


def morgan_from_smiles(
    smiles: str,
    n_bits: int = 2048,
    radius: int = 2,
    rdkit_python: Path | None = None,
) -> np.ndarray:
    rdkit_python = rdkit_python or Path(sys.executable)
    """Morgan FP from SMILES (2D; LIT-PCBA ligands without poses)."""
    import subprocess
    import tempfile

    arr = np.zeros(n_bits, dtype=np.float32)
    if not smiles.strip():
        return arr
    if not rdkit_python.is_file():
        return arr
    with tempfile.TemporaryDirectory(prefix="vs_smi_fp_") as tmp:
        out = Path(tmp) / "fp.npy"
        worker = Path(tmp) / "w.py"
        worker.write_text(
            "import sys\nfrom rdkit import Chem\nfrom rdkit.Chem import AllChem\n"
            "import numpy as np\n"
            "smi,out,n_bits,radius=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4])\n"
            "arr=np.zeros(n_bits,dtype=np.float32)\n"
            "mol=Chem.MolFromSmiles(smi)\n"
            "if mol is not None:\n"
            "  bv=AllChem.GetMorganFingerprintAsBitVect(mol,radius,nBits=n_bits)\n"
            "  [arr.__setitem__(i,1.0) for i in bv.GetOnBits()]\n"
            "np.save(out,arr)\n"
        )
        try:
            proc = subprocess.run(
                [str(rdkit_python), str(worker), smiles, str(out), str(n_bits), str(radius)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode == 0 and out.is_file():
                return np.load(out)
        except (OSError, subprocess.TimeoutExpired):
            pass
    return arr


def morgan_from_mol2(
    mol2_path: Path,
    n_bits: int = 2048,
    radius: int = 2,
    obabel: Path | None = None,
) -> np.ndarray:
    obabel = obabel or _obabel_bin()
    mol2_path = Path(mol2_path)
    for fn in (
        lambda: _try_rdkit_morgan(mol2_path, n_bits, radius),
        lambda: _obabel_morgan(mol2_path, n_bits, obabel),
    ):
        fp = fn()
        if fp is not None and fp.sum() > 0:
            return fp
    return _hash_fp_from_mol2_atoms(mol2_path, n_bits=n_bits)
