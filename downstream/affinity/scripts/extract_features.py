#!/usr/bin/env python3
"""Extract frozen NA-EGNN protein embeddings + ligand fingerprints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rootutils
import torch
from torch_geometric.loader import DataLoader
from tqdm.auto import tqdm

AFFINITY_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = AFFINITY_ROOT.parents[1]
sys.path.insert(0, str(AFFINITY_ROOT / "src"))

from labels import (  # noqa: E402
    build_manifest,
    resolve_casf_core_ids,
    load_pdbbind_labels,
    load_split_ids,
)
from ligand_features import morgan_fingerprint  # noqa: E402
from na_egnn_encoder import NAEGNNFeatureExtractor  # noqa: E402

rootutils.setup_root(str(REPO_ROOT), indicator=".project-root", pythonpath=True)

from src.datasets.binding_dataset import BindingDataset, GraphInfo  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ckpt-path",
        required=True,
        help="NA-EGNN binding-site checkpoint from src/train.py",
    )
    parser.add_argument(
        "--data-root",
        default=str(REPO_ROOT / "data/data/pdbbind2020"),
    )
    parser.add_argument(
        "--labels-csv",
        default=str(AFFINITY_ROOT / "data/pdbbind_labels.csv"),
    )
    parser.add_argument(
        "--split-file",
        default=None,
        help="Optional explicit split file (one PDB code per line).",
    )
    parser.add_argument(
        "--ligand-fp-cache",
        default=str(AFFINITY_ROOT / "data/ligand_morgan2048.json"),
    )
    parser.add_argument(
        "--split",
        choices=[
            "train",
            "valid",
            "test",
            "casf",
            "all",
            "train_no_casf",
            "valid_no_casf",
            "casf2016_core",
            "train_all_no_casf",
            "train_general_no_casf",
        ],
        default="train_no_casf",
    )
    parser.add_argument("--output-dir", default=str(AFFINITY_ROOT / "features"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def resolve_split_ids(args: argparse.Namespace, raw_root: Path) -> list[str] | None:
    if args.split_file:
        return load_split_ids(Path(args.split_file))
    if args.split == "all":
        return None
    if args.split in {"casf", "casf2016_core"}:
        split_affinity = AFFINITY_ROOT / "data/splits/casf2016_core"
        if split_affinity.is_file():
            return load_split_ids(split_affinity)
        return resolve_casf_core_ids(REPO_ROOT)
    if args.split in {
        "train_no_casf",
        "valid_no_casf",
        "train_all_no_casf",
        "train_general_no_casf",
    }:
        split_affinity = AFFINITY_ROOT / "data/splits" / args.split
        if args.split == "train_all_no_casf":
            split_affinity = AFFINITY_ROOT / "data/splits" / "train_no_casf"
            valid_affinity = AFFINITY_ROOT / "data/splits" / "valid_no_casf"
            if not split_affinity.is_file() or not valid_affinity.is_file():
                raise FileNotFoundError("Run scripts/build_splits.py first.")
            return sorted(set(load_split_ids(split_affinity)) | set(load_split_ids(valid_affinity)))
        if not split_affinity.is_file():
            raise FileNotFoundError(
                f"Missing {split_affinity}. Run scripts/build_splits.py first."
            )
        return load_split_ids(split_affinity)
    split_file = raw_root / "splits" / f"{args.split}_ids_pdbbind2020"
    return load_split_ids(split_file)


def load_ligand_fp_cache(cache_path: Path) -> dict[str, np.ndarray]:
    if not cache_path.is_file():
        return {}
    import json

    records = json.loads(cache_path.read_text())
    return {
        rec["pdb_code"].lower(): np.asarray(rec["ligand_fp"], dtype=np.float32)
        for rec in records
    }


def main() -> None:
    args = parse_args()
    raw_root = Path(args.data_root) / "raw"
    labels = load_pdbbind_labels(Path(args.labels_csv))
    split_ids = resolve_split_ids(args, Path(args.data_root))
    manifest = build_manifest(raw_root, labels, split_ids)
    if args.max_samples > 0:
        manifest = manifest[: args.max_samples]

    if not manifest:
        raise SystemExit("No samples found for the requested split.")

    output_dir = Path(args.output_dir) / args.split
    output_dir.mkdir(parents=True, exist_ok=True)

    graph_info = GraphInfo(
        max_neighbours=10,
        number_of_global_nodes=8,
        neigh_dist_cutoff=10,
    )
    protein_names = [m["pdb_code"] for m in manifest]
    dataset = BindingDataset(
        root=Path(args.data_root),
        protein_names=protein_names,
        graph_info=graph_info,
        label=f"affinity_{args.split}",
        random_rotations=False,
        sampling_strategy="center",
        sample_radius=False,
        n_jobs=1,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        follow_batch=["ligand", "ligand_coords", "bindingsite_center", "ligand_ids"],
    )

    extractor = NAEGNNFeatureExtractor.from_checkpoint(args.ckpt_path, device=args.device)

    fp_cache = load_ligand_fp_cache(Path(args.ligand_fp_cache))
    meta_by_folder = {m["folder_id"]: m for m in manifest}
    meta_by_code = {m["pdb_code"]: m for m in manifest}
    records = []
    try:
        for batch in tqdm(loader, desc=f"extract[{args.split}]"):
            feats = extractor.extract_batch(batch)
            for feat in feats:
                meta = meta_by_folder.get(feat.folder_id) or meta_by_code.get(feat.pdb_code)
                if meta is None:
                    continue
                lig_fp = fp_cache.get(meta["pdb_code"])
                if lig_fp is None:
                    lig_fp = morgan_fingerprint(Path(meta["ligand_path"]))
                bind_npz = Path(args.data_root) / "raw" / feat.folder_id / "binding.npz"
                if not bind_npz.is_file():
                    bind_npz = Path(args.data_root) / "raw" / meta["folder_id"] / "binding.npz"
                binding = np.load(bind_npz)
                ligand_coords = binding["ligand_coords"]
                out_path = output_dir / f"{meta['pdb_code']}.npz"
                np.savez_compressed(
                    out_path,
                    pdb_code=meta["pdb_code"],
                    folder_id=meta["folder_id"],
                    label=meta["label"],
                    ligand_fp=lig_fp,
                    vn_top1=feat.vn_top1,
                    vn_conf_weighted=feat.vn_conf_weighted,
                    pocket_weighted=feat.pocket_weighted,
                    residue_mean=feat.residue_mean,
                    esm_mean=feat.esm_mean,
                    seg_probs=feat.seg_probs,
                    vn_confidence=feat.vn_confidence,
                    residue_hidden=feat.residue_hidden,
                    esm_per_residue=feat.esm_per_residue,
                    res_coords=feat.res_coords,
                    vn_pos_top1=feat.vn_pos_top1,
                    ligand_coords=ligand_coords,
                )
                records.append(
                    {
                        "pdb_code": meta["pdb_code"],
                        "folder_id": meta["folder_id"],
                        "label": meta["label"],
                        "feature_path": str(out_path),
                    }
                )
    finally:
        extractor.close()

    index_path = output_dir / "index.json"
    with index_path.open("w") as fh:
        json.dump(records, fh, indent=2)
    print(f"Saved {len(records)} feature files to {output_dir}")


if __name__ == "__main__":
    main()
