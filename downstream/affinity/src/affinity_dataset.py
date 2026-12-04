"""Dataset loader for pocket-ligand affinity feature caches."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset

from pocket_utils import ligand_centroid, select_pocket_indices


class PocketAffinityDataset(Dataset):
    def __init__(
        self,
        index_path: Path,
        *,
        max_residues: int = 64,
        pocket_radius: float = 8.0,
        feature_type: str = "na_egnn",
        preload: bool = True,
    ):
        self.records = json.loads(index_path.read_text())
        self.max_residues = max_residues
        self.pocket_radius = pocket_radius
        self.feature_type = feature_type
        self._cache: List[Dict[str, torch.Tensor]] | None = None
        if preload:
            self._cache = [self._load_item(i) for i in range(len(self.records))]

    def __len__(self) -> int:
        return len(self.records)

    def _load_item(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        data = np.load(rec["feature_path"])

        res_coords = data["res_coords"]
        seg_probs = data["seg_probs"]
        vn_pos = data["vn_pos_top1"]
        ligand_coords = data["ligand_coords"]
        na_egnn_feat = data["residue_hidden"]
        esm_feat = data["esm_per_residue"]

        if self.feature_type == "esm":
            residue_feat = esm_feat
        elif self.feature_type in ("hybrid", "na_egnn", "vaegnn"):
            residue_feat = na_egnn_feat
        else:
            residue_feat = na_egnn_feat

        pocket_idx = select_pocket_indices(
            res_coords,
            vn_pos,
            seg_probs,
            radius=self.pocket_radius,
        )

        hidden_dim = residue_feat.shape[1]
        padded = np.zeros((self.max_residues, hidden_dim), dtype=np.float32)
        esm_padded = np.zeros((self.max_residues, esm_feat.shape[1]), dtype=np.float32)
        mask = np.zeros((self.max_residues,), dtype=bool)
        seg_pad = np.zeros((self.max_residues,), dtype=np.float32)
        dist_pad = np.zeros((self.max_residues,), dtype=np.float32)

        if pocket_idx.size > 0:
            take = pocket_idx[: self.max_residues]
            k = len(take)
            padded[:k] = residue_feat[take]
            esm_padded[:k] = esm_feat[take]
            mask[:k] = True
            seg_pad[:k] = seg_probs[take]
            dist_pad[:k] = np.linalg.norm(res_coords[take] - vn_pos, axis=1)

        lig_cent = ligand_centroid(ligand_coords)
        vn_to_lig = float(np.linalg.norm(vn_pos - lig_cent))
        geo = np.array(
            [
                vn_to_lig,
                float(seg_probs.max()),
                float(mask.sum()),
                float(dist_pad[mask].mean() if mask.any() else 0.0),
            ],
            dtype=np.float32,
        )

        out = {
            "pocket_hidden": torch.from_numpy(padded),
            "pocket_mask": torch.from_numpy(mask),
            "seg_probs": torch.from_numpy(seg_pad),
            "vn_dist": torch.from_numpy(dist_pad),
            "vn_hidden": torch.from_numpy(data["vn_top1"]),
            "ligand_fp": torch.from_numpy(data["ligand_fp"]),
            "geo_feat": torch.from_numpy(geo),
            "label": torch.tensor(float(data["label"]), dtype=torch.float32),
        }
        if self.feature_type == "hybrid":
            out["esm_hidden"] = torch.from_numpy(esm_padded)
        return out

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self._cache is not None:
            return self._cache[idx]
        return self._load_item(idx)


def collate_pocket_batch(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for key in batch[0]:
        out[key] = torch.stack([item[key] for item in batch], dim=0)
    return out
