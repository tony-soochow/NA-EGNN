"""Resolve feature .npz paths when index.json was generated on another machine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List


def affinity_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_npz_path(record: dict, feature_root: Path | None = None) -> Path:
    root = feature_root or affinity_root()
    raw = Path(record["feature_path"])
    if raw.is_file():
        return raw
    local = root / "features" / raw.parent.name / raw.name
    if local.is_file():
        return local
    for split in (
        "train_refined_general_no_casf",
        "train_no_casf",
        "train_general_no_casf",
        "casf2016_core",
        "valid_no_casf",
    ):
        for stem in (record.get("pdb_code"), record.get("folder_id")):
            if not stem:
                continue
            cand = root / "features" / split / f"{stem}.npz"
            if cand.is_file():
                return cand
    raise FileNotFoundError(record["feature_path"])


def load_index_records(split_name: str, feature_root: Path | None = None) -> List[dict]:
    root = feature_root or affinity_root()
    index_path = root / "features" / split_name / "index.json"
    return json.loads(index_path.read_text())