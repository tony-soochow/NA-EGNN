"""Smina (AutoDock Vina fork) docking backend."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from dock_rmsd import docked_rmsd_to_crystal
from pocket_box import PocketBox
from prep_structures import (
    DEFAULT_OBABEL,
    crystal_coords_from_holo,
    crystal_coords_from_ligand_pdb,
    prepare_ligand_pdbqt_from_holo,
    prepare_ligand_pdbqt_from_pdb,
    prepare_receptor_pdbqt,
    resolve_holo_pdb,
    resolve_ligand_pdb,
    _ligand_resname_from_raw,
)

def find_smina_binary() -> Optional[str]:
    for candidate in (
        os.environ.get("SMINA_BIN"),
        shutil.which("smina"),
    ):
        if candidate and Path(candidate).is_file():
            return str(candidate)
    return None


def smina_available() -> bool:
    obabel_ok = DEFAULT_OBABEL.is_file() or shutil.which("obabel")
    return find_smina_binary() is not None and bool(obabel_ok)


def run_smina_docking(
    protein_pdb: Path,
    raw_dir: Path,
    protein_id: str,
    dataset: str,
    box: PocketBox,
    p2rank_root: Path,
    manifest: Optional[Dict[str, str]] = None,
    exhaustiveness: int = 16,
    num_modes: int = 9,
    cpu: int = 2,
    smina_bin: Optional[str] = None,
    obabel_bin: Path = DEFAULT_OBABEL,
    ligand_reference_center: Optional[np.ndarray] = None,
    randomize_ligand: bool = True,
    random_seed: int = 0,
) -> Tuple[float, float, str]:
    """Dock and return ``(rmsd, best_affinity, log)``."""
    smina = smina_bin or find_smina_binary()
    if smina is None:
        raise RuntimeError("smina binary not found")
    if not obabel_bin.is_file():
        raise RuntimeError(f"obabel not found at {obabel_bin}")

    pick_center = ligand_reference_center
    if pick_center is None:
        pick_center = np.asarray(box.center, dtype=float)

    standalone_lig = resolve_ligand_pdb(raw_dir)
    holo_pdb: Optional[Path] = None
    resname: Optional[str] = None

    if standalone_lig is not None:
        crystal, _ = crystal_coords_from_ligand_pdb(standalone_lig)
    else:
        resname = _ligand_resname_from_raw(raw_dir)
        if not resname:
            raise FileNotFoundError(f"No ligand_0.pdb or ligand_*.sdf in {raw_dir}")
        holo_pdb = resolve_holo_pdb(protein_id, dataset, p2rank_root, manifest)
        crystal, _ = crystal_coords_from_holo(
            holo_pdb, resname, reference_center=pick_center
        )

    with tempfile.TemporaryDirectory(prefix="naegnn_dock_") as tmp:
        tmp_path = Path(tmp)
        rec = tmp_path / "receptor.pdbqt"
        lig_pdb = tmp_path / "ligand.pdb"
        lig = tmp_path / "ligand.pdbqt"
        out = tmp_path / "docked.pdbqt"

        prepare_receptor_pdbqt(protein_pdb, rec, obabel=obabel_bin)
        if standalone_lig is not None:
            shutil.copy2(standalone_lig, lig_pdb)
            prepare_ligand_pdbqt_from_pdb(
                standalone_lig,
                lig,
                obabel=obabel_bin,
                box_center=np.asarray(box.center, dtype=float),
                randomize_pose=randomize_ligand,
                random_seed=random_seed,
            )
        else:
            from prep_structures import write_ligand_pdb_from_holo

            assert holo_pdb is not None and resname is not None
            write_ligand_pdb_from_holo(
                holo_pdb, resname, lig_pdb, reference_center=pick_center
            )
            prepare_ligand_pdbqt_from_holo(
                holo_pdb,
                resname,
                lig,
                obabel=obabel_bin,
                reference_center=pick_center,
                box_center=np.asarray(box.center, dtype=float),
                randomize_pose=randomize_ligand,
                random_seed=random_seed,
            )

        cx, cy, cz = box.center
        sx, sy, sz = box.size
        cmd = [
            smina,
            "--receptor",
            str(rec),
            "--ligand",
            str(lig),
            "--center_x",
            str(float(cx)),
            "--center_y",
            str(float(cy)),
            "--center_z",
            str(float(cz)),
            "--size_x",
            str(float(sx)),
            "--size_y",
            str(float(sy)),
            "--size_z",
            str(float(sz)),
            "--exhaustiveness",
            str(exhaustiveness),
            "--num_modes",
            str(num_modes),
            "--cpu",
            str(max(1, int(cpu))),
            "--out",
            str(out),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        log = (proc.stdout or "") + (proc.stderr or "")
        if proc.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
            raise RuntimeError(f"smina failed for {protein_id}:\n{log[-2000:]}")

        affinity, _ = _parse_best_mode(log)
        # Always measure vs crystal holo — not vs randomized input pose.
        rmsd = docked_rmsd_to_crystal(
            out, crystal, crystal_lig_pdb=lig_pdb, obabel=obabel_bin
        )
        return rmsd, affinity, log


def _parse_best_mode(log: str) -> Tuple[float, float]:
    """Return ``(affinity, rmsd_lb)`` for docking mode 1 from smina stdout."""
    for line in log.splitlines():
        line = line.strip()
        if not line.startswith("1 "):
            continue
        parts = line.split()
        if len(parts) < 3:
            break
        try:
            return float(parts[1]), float(parts[2])
        except ValueError:
            break
    return float("nan"), float("nan")
