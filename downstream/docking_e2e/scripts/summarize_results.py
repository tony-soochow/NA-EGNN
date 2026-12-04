#!/usr/bin/env python3
"""Aggregate NA-EGNN e2e CSV results into summary tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

E2E_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, default=E2E_ROOT / "results")
    p.add_argument("--datasets", default="astex,casf2016,coach420,chen_apo")
    p.add_argument("--tags", default="e2e,e2e_refine,refine_v2")
    return p.parse_args()


def load_tagged(results_dir: Path, dataset: str, tag: str) -> pd.DataFrame | None:
    if tag == "e2e":
        path = results_dir / f"{dataset}_e2e_results.csv"
    elif tag == "e2e_refine":
        path = results_dir / f"{dataset}_e2e_refine_results.csv"
    else:
        path = results_dir / tag / f"{dataset}_e2e_refine_results.csv"
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    df["tag"] = tag
    return df


def main() -> None:
    args = parse_args()
    parts = []
    for ds in args.datasets.split(","):
        ds = ds.strip()
        for tag in args.tags.split(","):
            tag = tag.strip()
            df = load_tagged(args.results_dir, ds, tag)
            if df is not None:
                parts.append(df)

    if not parts:
        raise SystemExit("No result CSV files found.")

    merged = pd.concat(parts, ignore_index=True)
    summary = (
        merged.groupby(["dataset", "method", "tag"])
        .agg(
            n=("rmsd", "count"),
            success_2A=("success_2A", "mean"),
            success_5A=("success_5A", "mean"),
            success_centroid_2A=("success_centroid_2A", "mean"),
            median_rmsd=("rmsd", "median"),
            median_centroid_A=("centroid_dist_A", "median"),
        )
        .reset_index()
        .sort_values(["dataset", "tag"])
    )
    args.results_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.results_dir / "e2e_results_all.csv", index=False)
    summary.to_csv(args.results_dir / "e2e_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
