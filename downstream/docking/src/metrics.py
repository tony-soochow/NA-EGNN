"""Aggregate docking benchmark metrics."""

from __future__ import annotations

from typing import Iterable, List

import numpy as np
import pandas as pd


def _finite_values(series: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(series), dtype=float)
    return arr[np.isfinite(arr)]


def success_rate(rmsd: Iterable[float], threshold: float) -> float:
    vals = _finite_values(rmsd)
    if vals.size == 0:
        return float("nan")
    return float(np.mean(vals <= threshold))


def summarize_method(df: pd.DataFrame, method: str) -> dict:
    sub = df.loc[df["method"] == method]
    rmsd = _finite_values(sub["rmsd_proxy"])
    center_err = _finite_values(sub["center_error"])
    box_hit = _finite_values(sub["box_hit"])

    return {
        "method": method,
        "n": int(len(sub)),
        "success_2A": success_rate(sub["rmsd_proxy"], 2.0),
        "success_5A": success_rate(sub["rmsd_proxy"], 5.0),
        "median_rmsd": float(np.median(rmsd)) if rmsd.size else float("nan"),
        "mean_rmsd": float(np.mean(rmsd)) if rmsd.size else float("nan"),
        "box_hit_rate": float(np.mean(box_hit)) if box_hit.size else float("nan"),
        "median_center_error": float(np.median(center_err)) if center_err.size else float("nan"),
        "mean_center_error": float(np.mean(center_err)) if center_err.size else float("nan"),
    }


def summarize_all(df: pd.DataFrame) -> pd.DataFrame:
    methods = sorted(df["method"].unique())
    rows: List[dict] = [summarize_method(df, m) for m in methods]
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("success_2A", ascending=False)
    return out
