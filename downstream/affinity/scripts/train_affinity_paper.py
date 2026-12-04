#!/usr/bin/env python3
"""Paper affinity protocol: frozen NA-EGNN + PLEC + HistGradientBoosting on CASF-2016."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

AFFINITY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AFFINITY_ROOT / "src"))

from feature_builder import PAPER_AFFINITY_BLOCKS, build_feature_matrix  # noqa: E402
from npz_io import load_index_records, resolve_npz_path  # noqa: E402
from plec_features import plec_contact_fingerprint  # noqa: E402
from regressor import compute_metrics, standardize_train_test  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--feature-dir", type=Path, default=AFFINITY_ROOT / "features")
    p.add_argument("--output-dir", type=Path, default=AFFINITY_ROOT / "results")
    p.add_argument("--train-split", default="train_no_casf")
    p.add_argument("--test-split", default="casf2016_core")
    p.add_argument(
        "--pocket-radius",
        type=float,
        default=7.0,
        help="Pocket residue shell radius (Å); 7.0 selected on train holdout in the paper.",
    )
    p.add_argument(
        "--pocket-prob",
        type=float,
        default=0.28,
        help="Segmentation prob threshold for pocket residues.",
    )
    p.add_argument("--holdout-frac", type=float, default=0.05)
    p.add_argument("--min-holdout", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--ensemble-seeds",
        default="42,43,44,45,46",
        help="Comma-separated seeds for HGBR test ensemble.",
    )
    return p.parse_args()


def load_split(feature_dir: Path, split: str) -> Tuple[List[dict], np.ndarray]:
    records = load_index_records(split, feature_dir)
    samples: List[dict] = []
    labels: List[float] = []
    for rec in records:
        path = resolve_npz_path(rec, feature_dir)
        data = np.load(path)
        samples.append(dict(data))
        labels.append(float(data["label"]))
    return samples, np.asarray(labels, dtype=np.float32)


def build_na_egnn_plec_matrix(
    samples: List[dict],
    *,
    radius: float,
    prob_threshold: float,
) -> np.ndarray:
    base = build_feature_matrix(
        samples,
        PAPER_AFFINITY_BLOCKS,
        radius=radius,
        prob_threshold=prob_threshold,
    )
    plec = np.stack(
        [
            plec_contact_fingerprint(s, radius=radius, prob_threshold=prob_threshold)
            for s in samples
        ],
        axis=0,
    )
    return np.concatenate([base, plec], axis=1).astype(np.float32)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s.strip()) for s in args.ensemble_seeds.split(",") if s.strip()]

    train_samples, y_train = load_split(args.feature_dir, args.train_split)
    test_samples, y_test = load_split(args.feature_dir, args.test_split)

    n = len(y_train)
    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(n)
    hold_n = max(int(args.holdout_frac * n), args.min_holdout)
    hold_idx, fit_idx = perm[:hold_n], perm[hold_n:]
    y_fit, y_hold = y_train[fit_idx], y_train[hold_idx]
    fit_samples = [train_samples[i] for i in fit_idx]
    hold_samples = [train_samples[i] for i in hold_idx]

    radius, prob_th = args.pocket_radius, args.pocket_prob
    hgbr_kw: Dict = dict(
        max_depth=12, learning_rate=0.03, max_iter=1200, l2_regularization=2.5
    )

    x_fit = build_na_egnn_plec_matrix(fit_samples, radius=radius, prob_threshold=prob_th)
    x_hold = build_na_egnn_plec_matrix(hold_samples, radius=radius, prob_threshold=prob_th)
    x_test = build_na_egnn_plec_matrix(test_samples, radius=radius, prob_threshold=prob_th)
    x_fit_z, x_hold_z, x_test_z, _, _ = standardize_train_test(x_fit, x_hold, x_test)

    hold_preds = []
    test_preds = []
    for seed in seeds:
        model = HistGradientBoostingRegressor(random_state=seed, **hgbr_kw)
        model.fit(x_fit_z, y_fit)
        hold_preds.append(model.predict(x_hold_z))
        test_preds.append(model.predict(x_test_z))

    hold_pred = np.mean(hold_preds, axis=0)
    test_pred = np.mean(test_preds, axis=0)
    hold_m = compute_metrics(y_hold, hold_pred)
    test_m = compute_metrics(y_test, test_pred)

    row = {
        "method": "NA-EGNN + PLEC + HGBR",
        "pocket_radius_A": radius,
        "pocket_prob_threshold": prob_th,
        "n_train_fit": len(y_fit),
        "n_train_holdout": len(y_hold),
        "n_test": len(y_test),
        "holdout_pearson": hold_m.pearson,
        "test_pearson": test_m.pearson,
        "test_spearman": test_m.spearman,
        "test_rmse": test_m.rmse,
        "ensemble_seeds": args.ensemble_seeds,
        "hgbr_config": json.dumps(hgbr_kw),
    }
    df = pd.DataFrame([row])
    csv_path = args.output_dir / "affinity_paper_summary.csv"
    df.to_csv(csv_path, index=False)

    md = [
        "# NA-EGNN + PLEC affinity (paper protocol)",
        "",
        f"- Train fit: `{args.train_split}` (internal holdout {hold_n} complexes)",
        f"- External test: `{args.test_split}` (CASF-2016 core, n={len(y_test)})",
        f"- Pocket shell: r={radius} Å, prob≥{prob_th}",
        f"- Regressor: HistGradientBoostingRegressor, {len(seeds)}-seed ensemble",
        "",
        f"| Holdout Pearson | **CASF Pearson** | CASF RMSE |",
        f"|-----------------|------------------|-----------|",
        f"| {hold_m.pearson:.3f} | **{test_m.pearson:.3f}** | {test_m.rmse:.3f} |",
    ]
    (args.output_dir / "affinity_paper_summary.md").write_text("\n".join(md) + "\n")

    print(df.to_string(index=False))
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()