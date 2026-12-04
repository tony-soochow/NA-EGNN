#!/usr/bin/env python3
"""Print markdown table from docking_results.csv."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

DOCKING_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DOCKING_ROOT / "src"))

from metrics import summarize_all  # noqa: E402


def to_markdown(df: pd.DataFrame) -> str:
    cols = [
        "method",
        "n",
        "success_2A",
        "success_5A",
        "median_rmsd",
        "box_hit_rate",
        "median_center_error",
    ]
    view = df[cols].copy()
    for c in ("success_2A", "success_5A", "box_hit_rate"):
        view[c] = (view[c] * 100).map(lambda x: f"{x:.1f}%")
    for c in ("median_rmsd", "median_center_error"):
        view[c] = view[c].map(lambda x: f"{x:.2f}")
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body = "\n".join(
        "| " + " | ".join(str(row[c]) for c in cols) + " |"
        for _, row in view.iterrows()
    )
    return "\n".join([header, sep, body])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results_csv", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    df = pd.read_csv(args.results_csv)
    summary = summarize_all(df)
    md = to_markdown(summary)
    print(md)
    if args.out:
        args.out.write_text(md + "\n")
        summary.to_csv(args.out.with_suffix(".csv"), index=False)


if __name__ == "__main__":
    main()
