"""Dataset for NA-EGNN end-to-end docking (protein graph + ligand pose labels)."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from torch_geometric.data import Batch, HeteroData
from torch_geometric.loader import DataLoader

import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.datasets.binding_dataset import BindingDataset  # noqa: E402
from src.datasets.utils import GraphInfo  # noqa: E402

from pose_utils import apply_rigid_transform, normalize_quaternion  # noqa: E402


@dataclass(frozen=True)
class DockingSplit:
    name: str
    raw_dir: Path
    split_file: Optional[Path]


def _read_ids(path: Path) -> List[str]:
    if not path.is_file():
        return []
    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]


def augment_ligand_pose(
    gt_coords: torch.Tensor,
    centroid: torch.Tensor,
    max_trans: float = 8.0,
    max_rot_deg: float = 180.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return randomized initial ligand pose for blind-docking training."""
    rel = gt_coords - centroid
    angle = random.random() * max_rot_deg * np.pi / 180.0
    axis = torch.randn(3)
    axis = axis / axis.norm().clamp(min=1e-6)
    x, y, z = axis
    c, s = float(np.cos(angle / 2)), float(np.sin(angle / 2))
    quat = normalize_quaternion(torch.tensor([c, x * s, y * s, z * s], dtype=rel.dtype))
    t = torch.empty(3).uniform_(-max_trans, max_trans)
    init = apply_rigid_transform(rel, t, quat) + centroid
    return init, t, quat


def attach_docking_fields(
    data: HeteroData,
    *,
    randomize: bool,
    max_trans: float = 8.0,
) -> HeteroData:
    gt = data["ligand"].ligand_coords.float()
    centroid = data.centroid.float()
    if randomize:
        init, _, _ = augment_ligand_pose(gt, centroid, max_trans=max_trans)
    else:
        init = gt.clone()
    data.ligand_coords_gt = gt
    data.ligand_coords_init = init
    data.ligand_coords_init = data.ligand_coords_init - centroid
    data.ligand_coords_gt = data.ligand_coords_gt - centroid
    data["atom"].pos = data["atom"].pos - centroid
    data["global_node"].pos = data["global_node"].pos - centroid
    data.centroid = torch.zeros_like(centroid)
    return data


class DockingGraphDataset(BindingDataset):
    """BindingDataset with ligand pose fields for e2e docking."""

    def __init__(self, *args, randomize_ligand: bool = True, max_ligand_trans: float = 8.0, **kwargs):
        self.randomize_ligand = randomize_ligand
        self.max_ligand_trans = max_ligand_trans
        super().__init__(*args, **kwargs)

    def get(self, idx: int) -> HeteroData:
        data = super().get(idx).clone()
        return attach_docking_fields(
            data,
            randomize=self.randomize_ligand,
            max_trans=self.max_ligand_trans,
        )


def build_docking_dataloader(
    split: DockingSplit,
    graph_info: GraphInfo,
    *,
    batch_size: int = 1,
    shuffle: bool = False,
    num_workers: int = 0,
    randomize_ligand: bool = True,
) -> DataLoader:
    ids = _read_ids(split.split_file) if split.split_file else sorted(
        d.name
        for d in split.raw_dir.iterdir()
        if d.is_dir() and (d / "binding.npz").is_file()
    )
    ds = DockingGraphDataset(
        root=split.raw_dir.parent,  # e.g. data/data/sc-pdb
        protein_names=ids,
        graph_info=graph_info,
        label=split.name,
        randomize_ligand=randomize_ligand,
        force_reload=False,
    )
    follow_batch = ["ligand", "ligand_coords", "bindingsite_center", "ligand_ids"]
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        follow_batch=follow_batch,
    )


DEFAULT_SPLITS = {
    "train": DockingSplit(
        name="train",
        raw_dir=Path("data/data/sc-pdb/raw"),
        split_file=Path("data/data/sc-pdb/splits/train_ids_scpdb"),
    ),
    "valid": DockingSplit(
        name="valid",
        raw_dir=Path("data/data/sc-pdb/raw"),
        split_file=Path("data/data/sc-pdb/splits/valid_ids_scpdb"),
    ),
    "astex": DockingSplit(
        name="astex",
        raw_dir=Path("downstream/docking/data/astex/raw"),
        split_file=None,
    ),
    "casf2016": DockingSplit(
        name="casf2016",
        # CASF raw lacks embeddings.npz; use PDBbind folders (4-char prefix match).
        raw_dir=Path("data/data/pdbbind2020/raw"),
        split_file=Path("downstream/docking/splits/casf2016/coreset_ids.txt"),
    ),
    "coach420": DockingSplit(
        name="coach420",
        raw_dir=Path("data/data/coach420/raw"),
        split_file=Path("data/data/coach420/splits/test_ids_coach420"),
    ),
    "chen_apo": DockingSplit(
        name="chen_apo",
        raw_dir=Path("downstream/docking/data/chen_apo/raw"),
        split_file=None,
    ),
    # PDBbind v2020 EquiBind time split (test n=363; Table 3 blind docking).
    "pdbbind_equibind_train": DockingSplit(
        name="pdbbind_equibind_train",
        raw_dir=Path("data/data/pdbbind2020/raw"),
        split_file=Path("data/data/pdbbind2020/splits/equibind_timesplit_train_ids"),
    ),
    "pdbbind_equibind_valid": DockingSplit(
        name="pdbbind_equibind_valid",
        raw_dir=Path("data/data/pdbbind2020/raw"),
        split_file=Path("data/data/pdbbind2020/splits/equibind_timesplit_valid_ids"),
    ),
    "pdbbind_equibind_test": DockingSplit(
        name="pdbbind_equibind_test",
        raw_dir=Path("data/data/pdbbind2020/raw"),
        split_file=Path("data/data/pdbbind2020/splits/equibind_timesplit_test_ids"),
    ),
}


def resolve_split(name: str, repo_root: Path) -> DockingSplit:
    if name not in DEFAULT_SPLITS:
        raise KeyError(f"Unknown split {name!r}. Choices: {sorted(DEFAULT_SPLITS)}")
    spec = DEFAULT_SPLITS[name]
    return DockingSplit(
        name=spec.name,
        raw_dir=(repo_root / spec.raw_dir).resolve(),
        split_file=(repo_root / spec.split_file).resolve() if spec.split_file else None,
    )
