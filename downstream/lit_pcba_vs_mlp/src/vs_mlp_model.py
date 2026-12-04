"""Frozen NA-EGNN protein embedding + trainable MLP for DUD-E VS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor


PROTEIN_MODES = {
    "vn_top1": ["vn_top1"],
    "pocket_weighted": ["pocket_weighted"],
    "combined": ["vn_top1", "pocket_weighted"],
    "full_naegnn": ["vn_top1", "vn_conf_weighted", "pocket_weighted", "residue_mean"],
}


def protein_vector(protein_npz: Dict[str, np.ndarray], mode: str) -> np.ndarray:
    if mode not in PROTEIN_MODES:
        raise ValueError(f"Unknown protein mode: {mode}")
    parts = [np.asarray(protein_npz[k], dtype=np.float32).ravel() for k in PROTEIN_MODES[mode]]
    return np.concatenate(parts, axis=0)


class VSMLP(nn.Module):
    """Concatenate frozen protein embedding with ligand FP → MLP → active logit."""

    def __init__(
        self,
        protein_dim: int,
        ligand_dim: int,
        hidden: int = 512,
        dropout: float = 0.25,
    ):
        super().__init__()
        in_dim = protein_dim + ligand_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, protein: Tensor, ligand: Tensor) -> Tensor:
        x = torch.cat([protein, ligand], dim=-1)
        return self.net(x).squeeze(-1)


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)

    @classmethod
    def fit(cls, x: np.ndarray) -> "Standardizer":
        mean = x.mean(axis=0)
        std = x.std(axis=0)
        std[std < 1e-6] = 1.0
        return cls(mean=mean, std=std)


def stack_batch(
    protein_vecs: List[np.ndarray],
    ligand_fps: List[np.ndarray],
    labels: List[int],
    prot_std: Standardizer | None,
    lig_std: Standardizer | None,
) -> Tuple[Tensor, Tensor, Tensor]:
    p = np.stack(protein_vecs, axis=0)
    l = np.stack(ligand_fps, axis=0)
    y = np.asarray(labels, dtype=np.float32)
    if prot_std is not None:
        p = prot_std.transform(p)
    if lig_std is not None:
        l = lig_std.transform(l)
    return (
        torch.from_numpy(p),
        torch.from_numpy(l),
        torch.from_numpy(y),
    )
