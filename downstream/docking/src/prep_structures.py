"""Structure preparation for smina / AutoDock Vina."""

from __future__ import annotations

import csv
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np


def _random_rotation_matrix(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def apply_random_pose_in_box(
    lig_pdb: Path,
    out_pdb: Path,
    box_center: np.ndarray,
    seed: int = 0,
) -> None:
    """Translate ligand centroid to ``box_center`` and apply random rotation."""
    lines = lig_pdb.read_text().splitlines()
    coords: List[np.ndarray] = []
    parsed: List[tuple[str, np.ndarray]] = []
    for line in lines:
        if not (line.startswith("HETATM") or line.startswith("ATOM")):
            continue
        c = np.array(
            [float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float
        )
        coords.append(c)
        parsed.append((line, c))
    if not coords:
        raise ValueError(f"No atoms in {lig_pdb}")
    arr = np.stack(coords)
    centroid = arr.mean(axis=0)
    rot = _random_rotation_matrix(seed)
    transformed = (arr - centroid) @ rot.T + np.asarray(box_center, dtype=float)

    out_lines: List[str] = []
    for (line, _), new_c in zip(parsed, transformed):
        new_line = (
            f"{line[:30]}{new_c[0]:8.3f}{new_c[1]:8.3f}{new_c[2]:8.3f}{line[54:]}"
        )
        out_lines.append(new_line)
    out_pdb.write_text("\n".join(out_lines) + "\nEND\n")

def _resolve_obabel() -> Path:
    import os

    env = os.environ.get("OBABEL_BIN")
    if env and Path(env).is_file():
        return Path(env)
    which = shutil.which("obabel")
    if which:
        return Path(which)
    return Path("/usr/bin/obabel")


DEFAULT_OBABEL = _resolve_obabel()


def _run_obabel(args: List[str], obabel: Path) -> None:
    cmd = [str(obabel), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"obabel failed ({' '.join(cmd)}):\n{proc.stderr or proc.stdout}"
        )


def prepare_receptor_pdbqt(
    protein_pdb: Path,
    out_pdbqt: Path,
    obabel: Path = DEFAULT_OBABEL,
) -> None:
    out_pdbqt.parent.mkdir(parents=True, exist_ok=True)
    _run_obabel(
        ["-h", "-i", "pdb", str(protein_pdb), "-O", str(out_pdbqt), "-xr"],
        obabel,
    )


def resolve_ligand_pdb(raw_dir: Path) -> Optional[Path]:
    """Return standalone ligand PDB if present (COACH420 / PDBbind layout)."""
    for name in ("ligand_0.pdb", "ligand.pdb"):
        path = raw_dir / name
        if path.is_file():
            return path
    return None


def _ligand_resname_from_pdb(lig_pdb: Path) -> Optional[str]:
    with lig_pdb.open() as fh:
        for line in fh:
            if line.startswith("HETATM") or line.startswith("ATOM"):
                if len(line) >= 20:
                    return line[17:20].strip().upper()
    return None


def _ligand_resname_from_raw(raw_dir: Path) -> Optional[str]:
    lig_pdb = resolve_ligand_pdb(raw_dir)
    if lig_pdb is not None:
        return _ligand_resname_from_pdb(lig_pdb)
    sdfs = sorted(raw_dir.glob("ligand_*.sdf"))
    if not sdfs:
        return None
    # ligand_0_HUP.sdf -> HUP
    m = re.match(r"ligand_\d+_(.+)\.sdf$", sdfs[0].name, re.I)
    return m.group(1).upper() if m else None


def _group_hetatm_lines(pdb_path: Path, resname: str) -> dict[tuple[str, str], List[str]]:
    resname = resname.upper()
    groups: dict[tuple[str, str], List[str]] = {}
    with pdb_path.open() as fh:
        for line in fh:
            if not (line.startswith("HETATM") or line.startswith("ATOM")):
                continue
            if len(line) < 21:
                continue
            if line[17:20].strip().upper() != resname:
                continue
            key = (line[21], line[22:26].strip())
            groups.setdefault(key, []).append(line.rstrip())
    return groups


def _group_centroid(lines: Sequence[str]) -> np.ndarray:
    coords = []
    for line in lines:
        element = line[77:79].strip() if len(line) > 77 else ""
        if element in ("H", "D"):
            continue
        coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    if not coords:
        coords = [
            [float(line[30:38]), float(line[38:46]), float(line[46:54])] for line in lines
        ]
    arr = np.asarray(coords, dtype=float)
    return arr.mean(axis=0)


def _select_ligand_group(
    groups: dict[tuple[str, str], List[str]],
    reference_center: Optional[np.ndarray] = None,
) -> List[str]:
    if not groups:
        return []
    if reference_center is not None and not np.isnan(reference_center).any():
        ref = np.asarray(reference_center, dtype=float)

        def dist(lines: List[str]) -> float:
            return float(np.linalg.norm(_group_centroid(lines) - ref))

        return min(groups.values(), key=dist)
    # Default: largest heavy-atom count
    return max(groups.values(), key=len)


def write_ligand_pdb_from_holo(
    holo_pdb: Path,
    resname: str,
    out_pdb: Path,
    reference_center: Optional[np.ndarray] = None,
) -> int:
    """Write one ligand instance as PDB; return heavy-atom count."""
    groups = _group_hetatm_lines(holo_pdb, resname)
    lines = _select_ligand_group(groups, reference_center)
    if not lines:
        raise FileNotFoundError(
            f"Ligand {resname!r} not found in holo structure {holo_pdb}"
        )
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    with out_pdb.open("w") as fh:
        fh.write("\n".join(lines) + "\nEND\n")
    heavy = sum(1 for ln in lines if len(ln) > 77 and ln[77].strip() not in ("H", "D"))
    return heavy if heavy else len(lines)


def crystal_coords_from_ligand_pdb(lig_pdb: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Heavy-atom coords from a standalone ligand PDB (all HETATM/ATOM records)."""
    coords: List[List[float]] = []
    elements: List[str] = []
    with lig_pdb.open() as fh:
        for line in fh:
            if not (line.startswith("HETATM") or line.startswith("ATOM")):
                continue
            element = line[77:79].strip() if len(line) > 77 else ""
            if element in ("H", "D"):
                continue
            if not element and len(line) >= 14:
                element = line[12:14].strip()[0]
            coords.append(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            )
            elements.append(element or "C")
    if not coords:
        raise ValueError(f"No heavy atoms in ligand PDB {lig_pdb}")
    return np.asarray(coords, dtype=float), np.asarray(elements)


def prepare_ligand_pdbqt_from_pdb(
    lig_pdb: Path,
    out_pdbqt: Path,
    obabel: Path = DEFAULT_OBABEL,
    box_center: Optional[np.ndarray] = None,
    randomize_pose: bool = True,
    random_seed: int = 0,
) -> int:
    with tempfile.TemporaryDirectory(prefix="naegnn_lig_") as tmp:
        src_pdb = lig_pdb
        if randomize_pose and box_center is not None:
            posed = Path(tmp) / "lig_posed.pdb"
            apply_random_pose_in_box(
                lig_pdb, posed, box_center, seed=random_seed
            )
            src_pdb = posed
        _run_obabel(
            ["-h", "-i", "pdb", str(src_pdb), "-O", str(out_pdbqt)],
            obabel,
        )
    crystal, _ = crystal_coords_from_ligand_pdb(lig_pdb)
    return int(crystal.shape[0])


def prepare_ligand_pdbqt_from_holo(
    holo_pdb: Path,
    resname: str,
    out_pdbqt: Path,
    obabel: Path = DEFAULT_OBABEL,
    reference_center: Optional[np.ndarray] = None,
    box_center: Optional[np.ndarray] = None,
    randomize_pose: bool = True,
    random_seed: int = 0,
) -> int:
    with tempfile.TemporaryDirectory(prefix="naegnn_lig_") as tmp:
        lig_pdb = Path(tmp) / "lig.pdb"
        n_atoms = write_ligand_pdb_from_holo(
            holo_pdb, resname, lig_pdb, reference_center=reference_center
        )
        src_pdb = lig_pdb
        if randomize_pose and box_center is not None:
            posed = Path(tmp) / "lig_posed.pdb"
            apply_random_pose_in_box(
                lig_pdb, posed, box_center, seed=random_seed
            )
            src_pdb = posed
        _run_obabel(
            ["-h", "-i", "pdb", str(src_pdb), "-O", str(out_pdbqt)],
            obabel,
        )
    return n_atoms


def resolve_holo_pdb(
    protein_id: str,
    dataset: str,
    p2rank_root: Path,
    manifest: Optional[dict] = None,
) -> Path:
    if dataset == "astex":
        path = p2rank_root / "joined" / "astex" / f"{protein_id.lower()}.pdb"
        if path.is_file():
            return path
    if dataset == "coach420":
        for stem in (protein_id, protein_id.lower(), protein_id.upper()):
            path = p2rank_root / "coach420" / f"{stem}.pdb"
            if path.is_file():
                return path
    if dataset == "chen_apo" and manifest and protein_id in manifest:
        holo_stem = manifest[protein_id]
        for base in (
            p2rank_root / "chen11" / f"{holo_stem}.pdb",
            p2rank_root / "chen11" / f"{holo_stem.lower()}.pdb",
        ):
            if base.is_file():
                return base
        manifest_csv = p2rank_root.parent / "manifests" / "chen_apo_pairs.csv"
        if manifest_csv.is_file():
            with manifest_csv.open(newline="") as fh:
                for row in csv.DictReader(fh):
                    if row.get("sample_id") == protein_id and row.get("holo_pdb"):
                        p = Path(row["holo_pdb"])
                        if p.is_file():
                            return p
    raise FileNotFoundError(
        f"Cannot resolve holo PDB for {dataset}/{protein_id}"
    )


def crystal_coords_from_holo(
    holo_pdb: Path,
    resname: str,
    reference_center: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (coords [N,3], elements) in PDB file order (heavy atoms only)."""
    groups = _group_hetatm_lines(holo_pdb, resname)
    lines = _select_ligand_group(groups, reference_center)
    coords: List[List[float]] = []
    elements: List[str] = []
    for line in lines:
        element = line[77:79].strip() if len(line) > 77 else ""
        if element in ("H", "D"):
            continue
        if not element and len(line) >= 14:
            element = line[12:14].strip()[0]
        coords.append(
            [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        )
        elements.append(element or "C")
    if not coords:
        raise ValueError(f"No heavy atoms for {resname} in {holo_pdb}")
    return np.asarray(coords, dtype=float), np.asarray(elements)
