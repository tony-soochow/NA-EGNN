#!/usr/bin/env python3
"""Extract frozen NA-EGNN protein vectors for LIT-PCBA receptors."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import rootutils
import torch
from torch_geometric.loader import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "downstream" / "affinity" / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))  # run_na_egnn_inference.py

rootutils.setup_root(str(REPO_ROOT), indicator=".project-root", pythonpath=True)

from na_egnn_encoder import NAEGNNFeatureExtractor  # noqa: E402
from run_na_egnn_inference import ScreeningBindingDataset, load_graph_info_from_ckpt  # noqa: E402


def parse_targets(arg: str, default_file: Path) -> list[str]:
    if arg.strip():
        return [t.strip() for t in arg.split(",") if t.strip()]
    return [
        ln.strip()
        for ln in default_file.read_text().splitlines()
        if ln.strip() and not ln.startswith("#")
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ckpt",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "lit_pcba_ave",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "features",
    )
    parser.add_argument(
        "--targets-file",
        type=Path,
        default=PROJECT_ROOT / "data" / "targets_all.txt",
    )
    parser.add_argument("--targets", default="")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    targets = parse_targets(args.targets, args.targets_file)
    dataset_root = args.data_root / "na_egnn_dataset"
    graph_info = load_graph_info_from_ckpt(args.ckpt)
    extractor = NAEGNNFeatureExtractor.from_checkpoint(str(args.ckpt), device=args.device)

    for target in targets:
        raw = dataset_root / "raw" / target
        if not (raw / "protein.pdb").is_file():
            raise FileNotFoundError(
                f"Missing {raw}/protein.pdb — prepare LIT-PCBA structures under lit_pcba_ave/ first."
            )

        ds = ScreeningBindingDataset(
            root=dataset_root,
            protein_names=[target],
            graph_info=graph_info,
            label=f"lit_pcba_{target}",
            force_reload=False,
        )
        batch = next(iter(DataLoader(ds, batch_size=1))).to(args.device)
        feats = extractor.extract_batch(batch)[0]

        out_dir = args.out_root / target
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            out_dir / "protein.npz",
            vn_top1=feats.vn_top1,
            vn_conf_weighted=feats.vn_conf_weighted,
            pocket_weighted=feats.pocket_weighted,
            residue_mean=feats.residue_mean,
            esm_mean=feats.esm_mean,
            vn_pos_top1=feats.vn_pos_top1,
            residue_hidden=feats.residue_hidden,
            seg_probs=feats.seg_probs,
            res_coords=feats.res_coords,
            esm_per_residue=feats.esm_per_residue,
            vn_confidence=feats.vn_confidence,
        )
        print(f"[OK] {target} -> {out_dir / 'protein.npz'}")

    extractor.close()


if __name__ == "__main__":
    main()