#!/usr/bin/env python3
"""Merge train + valid feature indices into train_all_no_casf."""

from __future__ import annotations

import json
from pathlib import Path

AFFINITY_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    feature_dir = AFFINITY_ROOT / "features"
    splits = ["train_no_casf", "valid_no_casf"]
    merged = []
    seen = set()
    for split in splits:
        records = json.loads((feature_dir / split / "index.json").read_text())
        for rec in records:
            code = rec["pdb_code"].lower()
            if code in seen:
                continue
            seen.add(code)
            merged.append(rec)

    out_dir = feature_dir / "train_all_no_casf"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "index.json").write_text(json.dumps(merged, indent=2))
    print(f"Merged {len(merged)} unique samples -> {out_dir / 'index.json'}")


if __name__ == "__main__":
    main()
