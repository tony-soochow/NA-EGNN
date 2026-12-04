#!/usr/bin/env python3
"""Train affinity regressors (frozen NA-EGNN; CASF held-out per paper splits)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

AFFINITY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AFFINITY_ROOT / "src"))

from regressor import (  # noqa: E402
    compute_metrics,
    standardize_train_test,
    train_mlp,
    train_random_forest,
)
from pocket_utils import esm_pocket_mean  # noqa: E402
from na_egnn_encoder import FEATURE_MODES, compose_feature_vector  # noqa: E402

MLP_MODES = list(FEATURE_MODES.keys())
RF_MODES = ["rf_morgan"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", default=str(AFFINITY_ROOT / "features"))
    parser.add_argument("--output-dir", default=str(AFFINITY_ROOT / "results"))
    parser.add_argument(
        "--train-split", default="train_no_casf", help="Training feature split name."
    )
    parser.add_argument(
        "--valid-split", default="valid_no_casf", help="Validation feature split name."
    )
    parser.add_argument(
        "--test-split",
        default="casf2016_core",
        help="External test split name (default: CASF-2016 core).",
    )
    parser.add_argument(
        "--modes",
        default=",".join(MLP_MODES + RF_MODES),
        help="Comma-separated feature modes.",
    )
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def load_split(feature_dir: Path, split: str) -> Tuple[List[str], List[dict], np.ndarray]:
    index_path = feature_dir / split / "index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing feature index: {index_path}")
    from npz_io import resolve_npz_path  # noqa: E402

    records = json.loads(index_path.read_text())

    samples: List[dict] = []
    labels: List[float] = []
    codes: List[str] = []
    for rec in records:
        data = np.load(resolve_npz_path(rec, feature_dir))
        samples.append(dict(data))
        labels.append(float(data["label"]))
        codes.append(rec["pdb_code"])
    return codes, samples, np.asarray(labels, dtype=np.float32)


def enrich_sample(sample: dict) -> dict:
    """Attach derived pocket-local ESM features when needed."""
    if "__esm_pocket_mean__" not in sample:
        sample = dict(sample)
        sample["__esm_pocket_mean__"] = esm_pocket_mean(
            sample["res_coords"],
            sample["vn_pos_top1"],
            sample["seg_probs"],
            sample["esm_per_residue"],
        )
    return sample


def build_matrix(samples: List[dict], mode: str) -> np.ndarray:
    feature_mode = "morgan_mlp" if mode == "rf_morgan" else mode
    rows = []
    needs_pocket_esm = "__esm_pocket_mean__" in FEATURE_MODES.get(feature_mode, [])
    for sample in samples:
        if needs_pocket_esm:
            sample = enrich_sample(sample)
        rows.append(
            compose_feature_vector(sample, feature_mode, ligand_fp=sample["ligand_fp"])
        )
    return np.stack(rows, axis=0)


def evaluate_mlp_mode(
    mode: str,
    x_train,
    x_val,
    x_test,
    y_train,
    y_val,
    y_test,
    args,
) -> Dict[str, float]:
    x_train, x_val, x_test, _, _ = standardize_train_test(x_train, x_val, x_test)
    model, history = train_mlp(
        x_train,
        y_train,
        x_val,
        y_val,
        hidden=args.hidden,
        dropout=args.dropout,
        lr=args.lr,
        max_epochs=args.max_epochs,
        patience=args.patience,
        device=args.device,
        seed=args.seed,
    )

    import torch

    model.eval()
    with torch.inference_mode():
        val_pred = model(torch.from_numpy(x_val).float().to(args.device)).cpu().numpy()
        test_pred = model(torch.from_numpy(x_test).float().to(args.device)).cpu().numpy()

    val_m = compute_metrics(y_val, val_pred)
    test_m = compute_metrics(y_test, test_pred)
    return {
        "mode": mode,
        "regressor": "mlp",
        "val_pearson": val_m.pearson,
        "val_spearman": val_m.spearman,
        "val_rmse": val_m.rmse,
        "val_mae": val_m.mae,
        "test_pearson": test_m.pearson,
        "test_spearman": test_m.spearman,
        "test_rmse": test_m.rmse,
        "test_mae": test_m.mae,
        "n_train": len(y_train),
        "n_val": len(y_val),
        "n_test": len(y_test),
        **history,
    }


def evaluate_rf_mode(
    x_train,
    x_val,
    x_test,
    y_train,
    y_val,
    y_test,
    args,
) -> Dict[str, float]:
    x_train, x_val, x_test, _, _ = standardize_train_test(x_train, x_val, x_test)
    model = train_random_forest(x_train, y_train, seed=args.seed)
    val_pred = model.predict(x_val)
    test_pred = model.predict(x_test)
    val_m = compute_metrics(y_val, val_pred)
    test_m = compute_metrics(y_test, test_pred)
    return {
        "mode": "rf_morgan",
        "regressor": "random_forest",
        "val_pearson": val_m.pearson,
        "val_spearman": val_m.spearman,
        "val_rmse": val_m.rmse,
        "val_mae": val_m.mae,
        "test_pearson": test_m.pearson,
        "test_spearman": test_m.spearman,
        "test_rmse": test_m.rmse,
        "test_mae": test_m.mae,
        "n_train": len(y_train),
        "n_val": len(y_val),
        "n_test": len(y_test),
        "best_val_rmse": val_m.rmse,
        "best_val_pearson": val_m.pearson,
    }


def main() -> None:
    args = parse_args()
    feature_dir = Path(args.feature_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _, train_samples, y_train = load_split(feature_dir, args.train_split)
    _, val_samples, y_val = load_split(feature_dir, args.valid_split)
    _, test_samples, y_test = load_split(feature_dir, args.test_split)

    rows = []
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        print(f"Evaluating mode={mode}")
        x_train = build_matrix(train_samples, mode)
        x_val = build_matrix(val_samples, mode)
        x_test = build_matrix(test_samples, mode)
        if mode == "rf_morgan":
            rows.append(
                evaluate_rf_mode(x_train, x_val, x_test, y_train, y_val, y_test, args)
            )
        else:
            rows.append(
                evaluate_mlp_mode(
                    mode, x_train, x_val, x_test, y_train, y_val, y_test, args
                )
            )

    summary = pd.DataFrame(rows).sort_values("test_pearson", ascending=False)
    summary_path = output_dir / "affinity_summary.csv"
    summary.to_csv(summary_path, index=False)

    md = [
        "# NA-EGNN affinity prediction (paper protocol)",
        "",
        f"- Train: `{args.train_split}` | Valid: `{args.valid_split}` | "
        f"External test: `{args.test_split}`",
        "- NA-EGNN frozen; regression head only.",
        "- CASF core PDB codes removed from train/valid to prevent leakage.",
        "",
        "| Method | Regressor | Val Pearson | **CASF Pearson** | CASF RMSE |",
        "|--------|-----------|-------------|------------------|-----------|",
    ]
    for _, row in summary.iterrows():
        md.append(
            f"| {row['mode']} | {row['regressor']} | {row['val_pearson']:.3f} | "
            f"**{row['test_pearson']:.3f}** | {row['test_rmse']:.3f} |"
        )
    (output_dir / "affinity_summary.md").write_text("\n".join(md) + "\n")

    print(summary.to_string(index=False))
    print(f"\nSaved to {summary_path}")


if __name__ == "__main__":
    main()
