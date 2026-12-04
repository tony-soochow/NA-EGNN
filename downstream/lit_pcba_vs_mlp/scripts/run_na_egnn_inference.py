#!/usr/bin/env python3
"""Minimal NA-EGNN graph loader for protein feature extraction."""

from __future__ import annotations

from pathlib import Path

import rootutils
import torch
from lightning import Trainer
from omegaconf import DictConfig
from torch.serialization import add_safe_globals
from torch_geometric.loader import DataLoader

add_safe_globals([DictConfig])
from omegaconf import OmegaConf

from src.datasets.binding_dataset import BindingDataset
from src.datasets.utils import GraphInfo


class ScreeningBindingDataset(BindingDataset):
    @property
    def raw_file_names(self):
        return list(self.protein_names)


def load_graph_info_from_ckpt(ckpt_path: Path) -> GraphInfo:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    backbone = payload.get("hyper_parameters", {}).get("backbone", {})
    return GraphInfo(
        max_neighbours=backbone.get("max_neighbours", 10),
        number_of_global_nodes=backbone.get("num_global_nodes", 8),
        neigh_dist_cutoff=backbone.get("atom_cutoff", 10.0),
    )


def load_binding_batch(ckpt_path: Path, dataset_root: Path, target: str, device: str):
    rootutils.setup_root(str(Path(__file__).resolve().parents[2]), indicator=".project-root", pythonpath=True)
    from src.wrappers.bindingsites import BindingSitesWrapper

    graph_info = load_graph_info_from_ckpt(ckpt_path)
    ds = ScreeningBindingDataset(
        root=dataset_root,
        protein_names=[target],
        graph_info=graph_info,
        label="lit_pcba_vs",
        force_reload=False,
    )
    batch = next(iter(DataLoader(ds, batch_size=1))).to(device)
    return batch, BindingSitesWrapper.load_from_checkpoint(str(ckpt_path), map_location=device)