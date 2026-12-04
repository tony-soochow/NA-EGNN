#!/usr/bin/env python3
"""Merge per-dataset docking summaries into one publication table."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

DEFAULT_DATASETS = (
    "astex",
    "casf2016",
    "coach420",
    "holo4k",
    "pdbbind2020",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "smina_v2",
    )
    parser.add_argument(
        "--datasets",
        default=",".join(DEFAULT_DATASETS),
        help="Comma-separated dataset ids",
    )
    args = parser.parse_args()

    rows = []
    for ds in [s.strip() for s in args.datasets.split(",") if s.strip()]:
        csv_path = args.results_dir / ds / "docking_summary.csv"
        if not csv_path.is_file():
            print(f"[skip] missing {csv_path}")
            continue
        df = pd.read_csv(csv_path)
        df.insert(0, "dataset", ds)
        rows.append(df)

    if not rows:
        raise SystemExit("No summary files found.")

    merged = pd.concat(rows, ignore_index=True)
    out_csv = args.results_dir / "docking_summary_all_datasets.csv"
    merged.to_csv(out_csv, index=False)

    pivot = merged.pivot_table(
        index="method",
        columns="dataset",
        values="success_2A",
        aggfunc="first",
    )
    pivot_path = args.results_dir / "success2A_pivot.csv"
    pivot.to_csv(pivot_path)

    print(f"Wrote {out_csv}")
    print(f"Wrote {pivot_path}")
    print("\nSuccess@2Å pivot:")
    print(pivot.round(3).to_string())


if __name__ == "__main__":
    main()
