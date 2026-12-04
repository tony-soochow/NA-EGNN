#!/usr/bin/env python3
"""LIT-PCBA virtual screening: frozen NA-EGNN embeddings + ligand FP + MLP."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from lit_pcba_vs_dataset import build_lit_pcba_samples  # noqa: E402
from training import evaluate_samples, train_one  # noqa: E402
from vs_common import split_stratified_holdout  # noqa: E402
from vs_mlp_model import Standardizer, VSMLP  # noqa: E402


def loto_folds(targets: list[str]) -> list[tuple[list[str], list[str]]]:
    return [([t for t in targets if t != h], [h]) for h in targets]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "lit_pcba_ave",
    )
    parser.add_argument(
        "--features-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "features",
    )
    parser.add_argument(
        "--fp-cache-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "fp_cache",
    )
    parser.add_argument("--targets", default="")
    parser.add_argument(
        "--targets-file",
        type=Path,
        default=PROJECT_ROOT / "data" / "targets_all.txt",
    )
    parser.add_argument(
        "--protocol",
        choices=("per_target", "loto", "single"),
        default="per_target",
        help="per_target=each target T train, V test (LIT-PCBA AVE); loto=cross-target",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.15,
        help="Fraction of T split held out for early stopping (per_target only)",
    )
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--train-targets", default="")
    parser.add_argument("--test-targets", default="")
    parser.add_argument(
        "--train-split",
        default="train",
        help="SMILES split for training (full|train if active_T.smi exists)",
    )
    parser.add_argument(
        "--eval-split",
        default="val",
        help="SMILES split for EF evaluation (full|val for held-out V)",
    )
    parser.add_argument(
        "--train-max-per-class",
        type=int,
        default=0,
        help="Cap actives/inactives per train target (0=all)",
    )
    parser.add_argument("--protein-mode", default="combined")
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--init-ckpt", type=Path, default=None, help="Optional DUD-E vs_mlp.pt")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "checkpoints")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.targets.strip():
        targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    else:
        targets = [
            ln.strip()
            for ln in args.targets_file.read_text().splitlines()
            if ln.strip() and not ln.startswith("#")
        ]
    if args.protocol == "per_target":
        folds = [([t], [t]) for t in targets]
    elif args.protocol == "single":
        train_t = [t.strip() for t in args.train_targets.split(",") if t.strip()]
        test_t = [t.strip() for t in args.test_targets.split(",") if t.strip()]
        if not train_t or not test_t:
            raise SystemExit("single protocol needs --train-targets and --test-targets")
        folds = [(train_t, test_t)]
    else:
        folds = loto_folds(targets)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_fold_metrics = []

    for fold_idx, (train_t, test_t) in enumerate(folds):
        t_samples = build_lit_pcba_samples(
            args.data_root,
            args.features_root,
            train_t,
            protein_mode=args.protein_mode,
            split=args.train_split,
            max_per_class=args.train_max_per_class,
            fp_cache_dir=args.fp_cache_dir,
            seed=args.seed,
        )
        eval_samples = build_lit_pcba_samples(
            args.data_root,
            args.features_root,
            test_t,
            protein_mode=args.protein_mode,
            split=args.eval_split,
            max_per_class=0,
            fp_cache_dir=args.fp_cache_dir,
            seed=args.seed,
        )
        if not t_samples or not eval_samples:
            print(f"[SKIP] fold {fold_idx}: empty train/test")
            continue

        if args.protocol == "per_target":
            train_samples, val_samples = split_stratified_holdout(
                t_samples, test_fraction=args.val_fraction, seed=args.seed
            )
            test_samples = eval_samples
        else:
            train_samples = t_samples
            val_samples = eval_samples
            test_samples = eval_samples

        prot_std = Standardizer.fit(np.stack([s.protein_vec for s in train_samples]))
        lig_std = Standardizer.fit(np.stack([s.ligand_fp for s in train_samples]))

        def make_loader(subset, shuffle=False):
            p = prot_std.transform(np.stack([s.protein_vec for s in subset]))
            l = lig_std.transform(np.stack([s.ligand_fp for s in subset]))
            y = np.array([s.label for s in subset], dtype=np.float32)
            ds = TensorDataset(torch.from_numpy(p), torch.from_numpy(l), torch.from_numpy(y))
            return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle)

        pdim = train_samples[0].protein_vec.shape[0]
        ldim = train_samples[0].ligand_fp.shape[0]
        model = VSMLP(pdim, ldim, hidden=args.hidden, dropout=args.dropout).to(args.device)
        if args.init_ckpt and args.init_ckpt.is_file():
            ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
            if ck.get("protein_dim") == pdim and ck.get("ligand_dim") == ldim:
                model.load_state_dict(ck["state_dict"], strict=True)

        model = train_one(
            model,
            make_loader(train_samples, shuffle=True),
            make_loader(val_samples),
            args.device,
            args.epochs,
            args.lr,
            args.weight_decay,
        )

        fold_dir = args.out_dir / f"target_{test_t[0]}"  # vs_mlp.pt + metrics.json
        fold_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "protein_mode": args.protein_mode,
                "protein_dim": pdim,
                "ligand_dim": ldim,
                "prot_mean": prot_std.mean,
                "prot_std": prot_std.std,
                "lig_mean": lig_std.mean,
                "lig_std": lig_std.std,
                "train_targets": train_t,
                "test_targets": test_t,
            },
            fold_dir / "vs_mlp.pt",
        )

        per_target = {}
        for t in test_t:
            sub = [s for s in test_samples if s.target == t]
            per_target[t] = evaluate_samples(model, sub, prot_std, lig_std, args.device)

        overall = evaluate_samples(model, test_samples, prot_std, lig_std, args.device)
        fold_report = {
            "protocol": args.protocol,
            "train_targets": train_t,
            "test_targets": test_t,
            "n_train_T": len(t_samples),
            "n_train_fit": len(train_samples),
            "n_val_T": len(val_samples),
            "n_test_V": len(test_samples),
            "train_split": args.train_split,
            "eval_split": args.eval_split,
            "overall": overall,
            "per_target": per_target,
        }
        (fold_dir / "metrics.json").write_text(json.dumps(fold_report, indent=2))
        all_fold_metrics.append(fold_report)
        print(json.dumps(fold_report, indent=2))

    if len(all_fold_metrics) > 1:
        summary = {
            "protocol": args.protocol,
            "n_targets": len(all_fold_metrics),
            "roc_auc_mean": float(np.mean([m["overall"]["roc_auc"] for m in all_fold_metrics])),
            "roc_auc_median": float(np.median([m["overall"]["roc_auc"] for m in all_fold_metrics])),
            "ef_1_mean": float(np.mean([m["overall"]["ef_1"] for m in all_fold_metrics])),
            "ef_1_median": float(np.median([m["overall"]["ef_1"] for m in all_fold_metrics])),
            "ef_5_mean": float(np.mean([m["overall"]["ef_5"] for m in all_fold_metrics])),
            "targets": all_fold_metrics,
        }
        out_name = "per_target_summary.json" if args.protocol == "per_target" else "loto_summary.json"
        summary_path = PROJECT_ROOT / "results" / out_name
        summary_path.write_text(json.dumps(summary, indent=2))
        print(f"\nSummary -> {summary_path}")


if __name__ == "__main__":
    main()
