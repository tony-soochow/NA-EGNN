#!/usr/bin/env python3
"""Evaluate NA-EGNN e2e docking: Success@2Å on ASTEX / CASF / etc."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rootutils
import torch
from torch_geometric.loader import DataLoader

E2E_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E2E_ROOT / "src"))

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.datasets.utils import GraphInfo  # noqa: E402

from docking_dataset import DockingGraphDataset, resolve_split  # noqa: E402
from docking_wrapper import NAEGNNDockingModule  # noqa: E402
from pose_utils import (  # noqa: E402
    clamped_rigid_pose,
    numpy_kabsch_rmsd,
    numpy_ligand_centroid_distance,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True, help="NA-EGNN dock checkpoint (.ckpt)")
    p.add_argument("--pretrained-ckpt", required=True, help="Original NA-EGNN ckpt used at train time")
    p.add_argument("--dataset", default="astex", help="Split name: astex, casf2016, valid, …")
    p.add_argument("--output-dir", type=Path, default=E2E_ROOT / "results")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--success-threshold", type=float, default=2.0)
    p.add_argument("--rmsd5-threshold", type=float, default=5.0)
    p.add_argument("--centroid-threshold", type=float, default=2.0)
    p.add_argument(
        "--randomize-ligand",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Random initial ligand pose (blind-docking eval protocol)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for ligand pose randomization (default: non-deterministic)",
    )
    p.add_argument(
        "--max-translation",
        type=float,
        default=8.0,
        help="Clamp translation (Å) for protein-fixed centroid reporting",
    )
    p.add_argument("--refine", action="store_true", help="Distance-map coordinate refinement")
    p.add_argument("--refine-steps", type=int, default=200)
    return p.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    repo = rootutils.find_root(search_from=__file__, indicator=".project-root")
    split = resolve_split(args.dataset, repo)
    graph_info = GraphInfo(max_neighbours=10, number_of_global_nodes=8, neigh_dist_cutoff=10.0)

    ids = []
    if split.split_file and split.split_file.is_file():
        ids = [
            l.strip()
            for l in split.split_file.read_text().splitlines()
            if l.strip() and not l.startswith("#")
        ]
    else:
        ids = sorted(
            d.name
            for d in split.raw_dir.iterdir()
            if d.is_dir() and (d / "binding.npz").is_file()
        )
    if args.max_samples > 0:
        ids = ids[: args.max_samples]

    ds = DockingGraphDataset(
        root=split.raw_dir.parent,
        protein_names=ids,
        graph_info=graph_info,
        label=split.name,
        randomize_ligand=args.randomize_ligand,
        force_reload=False,
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False)

    module = NAEGNNDockingModule.load_from_checkpoint(
        args.ckpt,
        pretrained_ckpt=args.pretrained_ckpt,
        map_location="cpu",
        strict=False,
        refine_steps=args.refine_steps if args.refine else 0,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module.to(device).eval()
    method = "naegnn_e2e_refine" if args.refine else "naegnn_e2e"

    rows = []
    for batch in loader:
        batch = batch.to(device)
        with torch.no_grad():
            out = module.forward_batch(batch)
        pred_kabsch = module.predict_pose(batch, graph_idx=0, refine=args.refine).cpu().numpy()
        gt = batch.ligand_coords_gt.cpu().numpy()
        if gt.ndim == 3:
            gt = gt[0]
        rmsd = numpy_kabsch_rmsd(pred_kabsch, gt)
        item = out["items"][0]
        init = batch.ligand_coords_init
        if init.dim() == 3:
            init = init[0]
        atom_mask = batch["atom"].batch == 0
        seg_probs = torch.sigmoid(out["pred_seg"][atom_mask].squeeze(-1))
        pocket_mask = seg_probs > 0.3
        if pocket_mask.sum() == 0:
            pocket_mask = torch.ones_like(seg_probs, dtype=torch.bool)
        residue_hidden, residue_pos, _, _, init2, _ = module._per_graph_ligand(batch, 0)
        _, _, x_vn, _ = module.pocket_model(batch)
        vn_h = x_vn[batch["global_node"].batch == 0]
        ho = module.dock_head(residue_hidden, residue_pos, vn_h, init2, pocket_mask=pocket_mask)
        pred_fixed = (
            clamped_rigid_pose(init2, ho.translation, ho.quaternion, max_trans=args.max_translation)
            .detach()
            .cpu()
            .numpy()
        )
        centroid_dist = numpy_ligand_centroid_distance(pred_fixed, gt)
        pid = batch.protein_name[0] if isinstance(batch.protein_name, list) else batch.protein_name
        rows.append(
            {
                "dataset": args.dataset,
                "protein_id": pid,
                "method": method,
                "rmsd": rmsd,
                "centroid_dist_A": centroid_dist,
                "success_2A": float(rmsd <= args.success_threshold),
                "success_5A": float(rmsd <= args.rmsd5_threshold),
                "success_centroid_2A": float(centroid_dist <= args.centroid_threshold),
            }
        )
        print(f"  {pid}: RMSD(Kabsch)={rmsd:.2f} Å, centroid(fixed)={centroid_dist:.2f} Å")

    df = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_e2e_refine_results.csv" if args.refine else "_e2e_results.csv"
    out_csv = args.output_dir / f"{args.dataset}{suffix}"
    df.to_csv(out_csv, index=False)
    if len(df):
        print(
            f"\n{args.dataset}: n={len(df)} "
            f"Success@{args.success_threshold}Å={df['success_2A'].mean():.3f} "
            f"Success@{args.rmsd5_threshold}Å={df['success_5A'].mean():.3f} "
            f"median RMSD={df['rmsd'].median():.3f} "
            f"median centroid={df['centroid_dist_A'].median():.3f} "
            f"Success@centroid {args.centroid_threshold}Å={df['success_centroid_2A'].mean():.3f}"
        )
    print(f"Wrote {out_csv}")


if __name__ == "__main__":
    main()
