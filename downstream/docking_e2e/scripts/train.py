#!/usr/bin/env python3
"""Train NA-EGNN end-to-end blind docking (PDBbind EquiBind split)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import lightning as L
import rootutils
import torch
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader as PyGDataLoader

E2E_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E2E_ROOT / "src"))

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.datasets.utils import GraphInfo  # noqa: E402

from docking_dataset import build_docking_dataloader, resolve_split  # noqa: E402
from docking_wrapper import NAEGNNDockingModule  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--pretrained-ckpt",
        required=True,
        help="NA-EGNN binding-site checkpoint (starting weights).",
    )
    p.add_argument("--output-dir", type=Path, default=E2E_ROOT / "runs" / "default")
    p.add_argument("--train-split", default="train")
    p.add_argument("--valid-split", default="valid")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--max-epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--backbone-lr", type=float, default=1e-5)
    p.add_argument("--freeze-backbone", action="store_true")
    p.add_argument("--pose-weight", type=float, default=1.0)
    p.add_argument("--dist-map-weight", type=float, default=0.5)
    p.add_argument("--pocket-weight", type=float, default=0.1)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--devices", type=int, default=1)
    p.add_argument("--limit-train", type=int, default=0, help="Debug: cap train samples.")
    p.add_argument("--limit-valid", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    repo = rootutils.find_root(search_from=__file__, indicator=".project-root")
    graph_info = GraphInfo(max_neighbours=10, number_of_global_nodes=8, neigh_dist_cutoff=10.0)

    train_loader = build_docking_dataloader(
        resolve_split(args.train_split, repo),
        graph_info,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        randomize_ligand=True,
    )
    valid_loader = build_docking_dataloader(
        resolve_split(args.valid_split, repo),
        graph_info,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        randomize_ligand=False,
    )
    if args.limit_train > 0:
        n = min(args.limit_train, len(train_loader.dataset))
        train_loader = PyGDataLoader(
            Subset(train_loader.dataset, range(n)),
            batch_size=args.batch_size,
            shuffle=True,
            follow_batch=["ligand", "ligand_coords", "bindingsite_center", "ligand_ids"],
        )
    if args.limit_valid > 0:
        n = min(args.limit_valid, len(valid_loader.dataset))
        valid_loader = PyGDataLoader(
            Subset(valid_loader.dataset, range(n)),
            batch_size=args.batch_size,
            follow_batch=["ligand", "ligand_coords", "bindingsite_center", "ligand_ids"],
        )

    model = NAEGNNDockingModule(
        pretrained_ckpt=args.pretrained_ckpt,
        lr=args.lr,
        backbone_lr=args.backbone_lr,
        freeze_backbone=args.freeze_backbone,
        pose_weight=args.pose_weight,
        dist_map_weight=args.dist_map_weight,
        pocket_weight=args.pocket_weight,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_cb = L.pytorch.callbacks.ModelCheckpoint(
        dirpath=args.output_dir / "checkpoints",
        monitor="val/loss",
        mode="min",
        save_top_k=3,
        filename="naegnn_dock_{epoch:03d}_{val/loss:.3f}",
    )
    trainer = L.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=args.devices if torch.cuda.is_available() else 1,
        default_root_dir=str(args.output_dir),
        callbacks=[ckpt_cb, L.pytorch.callbacks.EarlyStopping(monitor="val/loss", patience=15)],
        log_every_n_steps=10,
    )
    trainer.fit(model, train_loader, valid_loader)
    print(f"Training done. Checkpoints -> {args.output_dir / 'checkpoints'}")


if __name__ == "__main__":
    main()
