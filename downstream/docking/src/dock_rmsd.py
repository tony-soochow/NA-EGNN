"""RMSD between crystal and docked ligand coordinates."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional

import numpy as np

from prep_structures import DEFAULT_OBABEL


def _parse_pdbqt_coords(path: Path, model: int = 1) -> np.ndarray:
    coords: List[List[float]] = []
    current_model = 0
    with path.open() as fh:
        for line in fh:
            if line.startswith("MODEL"):
                current_model = int(line.split()[1])
                continue
            if current_model > model:
                break
            if line.startswith("ENDMDL") and current_model == model:
                break
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            ad_type = line[77:79].strip() if len(line) > 77 else ""
            if ad_type.upper().startswith("H"):
                continue
            coords.append(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            )
    if not coords:
        raise ValueError(f"No coordinates parsed from {path}")
    return np.asarray(coords, dtype=float)


def kabsch_rmsd(mobile: np.ndarray, target: np.ndarray) -> float:
    """Align ``mobile`` onto ``target`` and return heavy-atom RMSD."""
    if mobile.shape != target.shape:
        raise ValueError(
            f"Atom count mismatch for RMSD: {mobile.shape[0]} vs {target.shape[0]}"
        )
    p = target - target.mean(axis=0)
    q = mobile - mobile.mean(axis=0)
    c = q.T @ p
    v, _, wt = np.linalg.svd(c)
    d = np.sign(np.linalg.det(v @ wt))
    sm = np.diag([1.0, 1.0, d])
    rot = v @ sm @ wt
    q_aligned = q @ rot
    diff = p - q_aligned
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _obabel_to_sdf(in_path: Path, out_sdf: Path, obabel: Path) -> None:
    proc = subprocess.run(
        [str(obabel), str(in_path), "-O", str(out_sdf), "-d"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr or proc.stdout)


def rdkit_best_rmsd(
    crystal_lig_pdb: Path,
    docked_pdbqt: Path,
    obabel: Path = DEFAULT_OBABEL,
) -> float:
    """Heavy-atom RMSD via RDKit ``GetBestRMS`` (handles atom order / H)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    with tempfile.TemporaryDirectory(prefix="naegnn_rmsd_") as tmp:
        tmp_path = Path(tmp)
        ref_sdf = tmp_path / "ref.sdf"
        mob_sdf = tmp_path / "mob.sdf"
        _obabel_to_sdf(crystal_lig_pdb, ref_sdf, obabel)
        _obabel_to_sdf(docked_pdbqt, mob_sdf, obabel)
        ref = Chem.SDMolSupplier(str(ref_sdf), removeHs=True)[0]
        mob = Chem.SDMolSupplier(str(mob_sdf), removeHs=True)[0]
        if ref is None or mob is None:
            raise ValueError("RDKit failed to read ligands for RMSD")
        return float(AllChem.GetBestRMS(ref, mob))


def docked_rmsd_for_model(
    docked_pdbqt: Path,
    model: int,
    crystal_coords: np.ndarray,
    crystal_lig_pdb: Optional[Path] = None,
    obabel: Path = DEFAULT_OBABEL,
) -> float:
    """RMSD for a specific MODEL block in a multi-mode pdbqt."""
    with tempfile.TemporaryDirectory(prefix="naegnn_rmsd_m_") as tmp:
        tmp_path = Path(tmp)
        single = tmp_path / f"mode_{model}.pdbqt"
        lines: list[str] = []
        in_model = model == 1 and not any(
            l.startswith("MODEL") for l in docked_pdbqt.read_text().splitlines()
        )
        current = 0
        for line in docked_pdbqt.read_text().splitlines():
            if line.startswith("MODEL"):
                current = int(line.split()[1])
                in_model = current == model
                continue
            if line.startswith("ENDMDL"):
                if in_model:
                    break
                in_model = False
                continue
            if in_model:
                lines.append(line)
        if not lines:
            raise ValueError(f"Empty model {model} in {docked_pdbqt}")
        single.write_text("\n".join(lines) + "\n")
        return docked_rmsd_to_crystal(
            single, crystal_coords, crystal_lig_pdb=crystal_lig_pdb, obabel=obabel
        )


def docked_rmsd_to_crystal(
    docked_pdbqt: Path,
    crystal_coords: np.ndarray,
    crystal_lig_pdb: Optional[Path] = None,
    obabel: Path = DEFAULT_OBABEL,
) -> float:
    if crystal_lig_pdb is not None and crystal_lig_pdb.is_file():
        try:
            return rdkit_best_rmsd(crystal_lig_pdb, docked_pdbqt, obabel=obabel)
        except Exception:
            pass
    docked = _parse_pdbqt_coords(docked_pdbqt, model=1)
    if docked.shape[0] == crystal_coords.shape[0]:
        return kabsch_rmsd(docked, crystal_coords)
    n = min(len(docked), len(crystal_coords))
    if n == 0:
        return float("nan")
    return kabsch_rmsd(docked[:n], crystal_coords[:n])
