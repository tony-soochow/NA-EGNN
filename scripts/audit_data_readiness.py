#!/usr/bin/env python3
"""Audit raw data readiness for NA-EGNN binding-site training (Zenodo layout)."""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO / "data/data"
SPLIT = "scpdb"


def load_ids(path: Path) -> list[str] | None:
    if not path.exists():
        return None
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def filter_sc_pdb(names: list[str], dataset_path: Path) -> list[str]:
    bl = set(load_ids(dataset_path / "splits/scPDB_blacklist.txt") or [])
    lk = set(load_ids(dataset_path / "splits/scPDB_leakage.txt") or [])
    return [name for name in names if name not in bl and name not in lk]


def build_raw_index(dataset: Path) -> dict[str, Path]:
    raw = dataset / "raw"
    if not raw.is_dir():
        return {}
    index: dict[str, Path] = {}
    for entry in raw.iterdir():
        if entry.is_dir():
            index[entry.name] = entry
            if len(entry.name) >= 4:
                index.setdefault(entry.name[:4], entry)
    return index


def resolve_dir(index: dict[str, Path], name: str) -> Path | None:
    if name in index:
        return index[name]
    if len(name) == 4 and name in index:
        return index[name]
    return None


def audit_split(
    label: str,
    dataset: Path,
    ids_path: Path,
    required: tuple[str, ...],
) -> dict:
    ids = load_ids(ids_path)
    if ids is None:
        return {"status": "MISSING_SPLIT", "path": str(ids_path)}
    if label in ("train", "valid"):
        ids = filter_sc_pdb(ids, dataset)

    index = build_raw_index(dataset)
    missing = {fname: [] for fname in required}
    complete = 0
    for cid in ids:
        directory = resolve_dir(index, cid)
        if directory is None:
            for fname in required:
                missing[fname].append(f"{cid}:no_dir")
            continue
        if all((directory / fname).exists() for fname in required):
            complete += 1
        else:
            for fname in required:
                if not (directory / fname).exists():
                    missing[fname].append(cid)
    return {
        "expected": len(ids),
        "complete": complete,
        "missing": {k: len(v) for k, v in missing.items()},
        "sample_missing": {k: v[:5] for k, v in missing.items() if v},
    }


def main() -> None:
    required = ("protein.pdb", "binding.npz", "embeddings.npz")
    pdbbind = DATA_ROOT / "pdbbind2020"
    splits = pdbbind / "splits"
    print("=== NA-EGNN binding-site data audit ===")
    for label, fname in [
        ("train", f"train_ids_{SPLIT}"),
        ("valid", f"valid_ids_{SPLIT}"),
        ("test", "test_ids_pdbbind2020"),
    ]:
        report = audit_split(label, pdbbind, splits / fname, required)
        print(f"\n{pdbbind.name} / {label}: {report}")


if __name__ == "__main__":
    main()