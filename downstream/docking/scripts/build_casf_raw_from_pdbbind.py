#!/usr/bin/env python3
"""Materialize CASF-2016 core docking raw/ from PDBbind2020 local raw (symlinks).

When official CASF coreset tarball is unavailable, use the same 4-letter PDB
codes as downstream affinity (``casf2016_core`` split). Typical coverage: 266/285.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[3],
    )
    parser.add_argument(
        "--casf-out",
        type=Path,
        default=None,
        help="Default: <repo>/downstream/docking/data/casf2016",
    )
    args = parser.parse_args()

    repo = args.repo_root
    casf_root = args.casf_out or (repo / "downstream" / "docking" / "data" / "casf2016")
    raw_out = casf_root / "raw"
    splits_out = casf_root / "splits"
    raw_out.mkdir(parents=True, exist_ok=True)
    splits_out.mkdir(parents=True, exist_ok=True)

    split_file = repo / "downstream" / "affinity" / "data" / "splits" / "casf2016_core"
    pdb_raw = repo / "data" / "data" / "pdbbind2020" / "raw"
    codes = [l.strip().lower() for l in split_file.read_text().splitlines() if l.strip()]

    by_prefix: dict[str, list[str]] = {}
    for d in pdb_raw.iterdir():
        if not d.is_dir():
            continue
        if not (d / "binding.npz").is_file() or not (d / "protein.pdb").is_file():
            continue
        by_prefix.setdefault(d.name.lower()[:4], []).append(d.name)

    linked: list[str] = []
    missing: list[str] = []
    for code in codes:
        names = sorted(by_prefix.get(code[:4], []))
        pick = next((n for n in names if n.lower().startswith(code)), None)
        if pick is None and len(names) == 1:
            pick = names[0]
        if pick is None:
            missing.append(code)
            continue
        src = pdb_raw / pick
        dst = raw_out / code
        if dst.is_symlink() or dst.exists():
            if dst.is_symlink():
                dst.unlink()
            elif dst.is_dir():
                # keep existing real dir
                linked.append(code)
                continue
        dst.symlink_to(src.resolve())
        linked.append(code)

    (splits_out / "coreset_ids.txt").write_text("\n".join(codes) + "\n")
    (splits_out / "linked_ids.txt").write_text("\n".join(linked) + "\n")
    (splits_out / "missing_ids.txt").write_text("\n".join(missing) + "\n")
    print(f"CASF core codes: {len(codes)}")
    print(f"Linked raw dirs: {len(linked)} -> {raw_out}")
    print(f"Missing (no PDBbind raw): {len(missing)}")
    if missing:
        print("Missing sample:", ", ".join(missing[:12]))


if __name__ == "__main__":
    main()
