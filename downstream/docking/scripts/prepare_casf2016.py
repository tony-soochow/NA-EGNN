#!/usr/bin/env python3
"""Prepare CASF-2016 core set for the smina redocking pipeline."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

import numpy as np

import shutil

DEFAULT_OBABEL = Path(
    __import__("os").environ.get("OBABEL_BIN")
    or shutil.which("obabel")
    or "/usr/bin/obabel"
)


def _parse_coreset_ids(coreset_dat: Path) -> list[str]:
    ids: list[str] = []
    for line in coreset_dat.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        code = line.split()[0].lower()
        if re.fullmatch(r"[0-9][a-z0-9]{3}", code):
            ids.append(code)
    return ids


def _ca_coords(protein_pdb: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    coords: list[list[float]] = []
    names: list[str] = []
    res_ids: list[int] = []
    chains: list[str] = []
    with protein_pdb.open() as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            if line[12:16].strip() != "CA":
                continue
            coords.append(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            )
            names.append(line[17:20].strip())
            res_ids.append(int(line[22:26]))
            chains.append(line[21] or "A")
    if not coords:
        raise ValueError(f"No Cα atoms in {protein_pdb}")
    return (
        np.asarray(coords, dtype=np.float32),
        np.asarray(names),
        np.asarray(res_ids, dtype=np.int64),
        np.asarray(chains),
    )


def _ligand_coords_from_pdb(lig_pdb: Path) -> np.ndarray:
    coords: list[list[float]] = []
    with lig_pdb.open() as fh:
        for line in fh:
            if not (line.startswith("HETATM") or line.startswith("ATOM")):
                continue
            element = line[77:79].strip() if len(line) > 77 else ""
            if element in ("H", "D"):
                continue
            coords.append(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            )
    if not coords:
        raise ValueError(f"No heavy atoms in {lig_pdb}")
    return np.asarray(coords, dtype=np.float64)


def _pocket_center(pocket_pdb: Path) -> np.ndarray:
    coords: list[list[float]] = []
    with pocket_pdb.open() as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            element = line[77:79].strip() if len(line) > 77 else ""
            if element in ("H", "D"):
                continue
            coords.append(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            )
    if not coords:
        raise ValueError(f"No atoms in {pocket_pdb}")
    arr = np.asarray(coords, dtype=np.float32)
    return arr.mean(axis=0)


def _sdf_to_pdb(sdf: Path, out_pdb: Path, obabel: Path) -> None:
    proc = subprocess.run(
        [str(obabel), "-i", "sdf", str(sdf), "-O", str(out_pdb)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not out_pdb.is_file():
        raise RuntimeError(
            f"obabel failed for {sdf}:\n{proc.stderr or proc.stdout}"
        )


def prepare_one(
    pdb_code: str,
    coreset_root: Path,
    raw_root: Path,
    obabel: Path,
) -> None:
    src = coreset_root / pdb_code
    if not src.is_dir():
        raise FileNotFoundError(src)
    dst = raw_root / pdb_code
    dst.mkdir(parents=True, exist_ok=True)

    protein_src = src / f"{pdb_code}_protein.pdb"
    pocket_src = src / f"{pdb_code}_pocket.pdb"
    lig_sdf = src / f"{pdb_code}_ligand.sdf"
    if not protein_src.is_file() or not lig_sdf.is_file() or not pocket_src.is_file():
        raise FileNotFoundError(f"Missing CASF files for {pdb_code}")

    protein_dst = dst / "protein.pdb"
    if not protein_dst.exists() or protein_dst.stat().st_mtime < protein_src.stat().st_mtime:
        protein_dst.write_text(protein_src.read_text())

    lig_pdb = dst / "ligand_0.pdb"
    if not lig_pdb.exists() or lig_pdb.stat().st_mtime < lig_sdf.stat().st_mtime:
        _sdf_to_pdb(lig_sdf, lig_pdb, obabel)

    res_coords, res_names, res_ids, chains = _ca_coords(protein_dst)
    lig_coords = _ligand_coords_from_pdb(lig_pdb)
    pocket_center = _pocket_center(pocket_src)
    lig_center = lig_coords.mean(axis=0).astype(np.float32)

    binding_residues = np.zeros(len(res_coords), dtype=bool)
    tree = None
    if len(res_coords):
        from scipy.spatial import cKDTree

        tree = cKDTree(res_coords)
        near = tree.query_ball_point(lig_center, 4.0)
        for idx in near:
            binding_residues[idx] = True

    np.savez(
        dst / "binding.npz",
        binding_residues=binding_residues,
        binding_site_centers=pocket_center.reshape(1, 3),
        res_coords=res_coords,
        res_names=res_names,
        res_ids=res_ids,
        chains=chains,
        res_depths=np.zeros(len(res_coords), dtype=np.float64),
        ligand_coords=lig_coords,
        ligand_ids=np.arange(len(lig_coords), dtype=np.int64),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--casf-root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "casf2016",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Output raw dir (default: <casf-root>/raw)",
    )
    parser.add_argument(
        "--coreset-dat",
        type=Path,
        default=None,
        help="CoreSet.dat path (default: <casf-root>/power_docking/CoreSet.dat)",
    )
    parser.add_argument("--obabel", type=Path, default=DEFAULT_OBABEL)
    args = parser.parse_args()

    coreset_root = args.casf_root / "coreset"
    raw_root = args.raw_dir or (args.casf_root / "raw")
    coreset_dat = args.coreset_dat or (args.casf_root / "power_docking" / "CoreSet.dat")
    split_dir = args.casf_root / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)

    ids = _parse_coreset_ids(coreset_dat)
    ok, failed = 0, []
    for code in ids:
        try:
            prepare_one(code, coreset_root, raw_root, args.obabel)
            ok += 1
        except Exception as exc:
            failed.append((code, str(exc)))

    split_path = split_dir / "coreset_ids.txt"
    split_path.write_text("\n".join(ids) + "\n")
    print(f"Prepared {ok}/{len(ids)} complexes -> {raw_root}")
    if failed:
        print(f"Failed ({len(failed)}):")
        for code, msg in failed[:10]:
            print(f"  {code}: {msg}")


if __name__ == "__main__":
    main()
