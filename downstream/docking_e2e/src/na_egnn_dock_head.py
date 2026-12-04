"""End-to-end docking head on top of NA-EGNN residue / VN representations."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ligand_gnn import LigandGNN
from pose_utils import apply_rigid_transform, normalize_quaternion, pairwise_distance_map


@dataclass
class DockHeadOutput:
    pred_coords: Tensor
    translation: Tensor
    quaternion: Tensor
    dist_map_pred: Tensor
    ligand_hidden: Tensor


class LigandAtomEncoder(nn.Module):
    """Encode ligand heavy-atom coordinates (coord MLP + optional GNN)."""

    def __init__(self, hidden: int = 128, use_gnn: bool = True):
        super().__init__()
        self.use_gnn = use_gnn
        self.coord_mlp = nn.Sequential(
            nn.Linear(3, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.atom_idx_emb = nn.Embedding(256, hidden)
        self.gnn = LigandGNN(hidden) if use_gnn else None

    def forward(self, coords: Tensor) -> Tensor:
        m = coords.shape[0]
        idx = torch.arange(m, device=coords.device).clamp(max=255)
        h = self.coord_mlp(coords) + self.atom_idx_emb(idx)
        if self.gnn is not None:
            h = h + self.gnn(coords)
        return h


class ProteinLigandInteraction(nn.Module):
    """Cross-attention readout between protein residues and ligand atoms."""

    def __init__(self, residue_dim: int, lig_dim: int = 128, hidden: int = 128):
        super().__init__()
        self.res_proj = nn.Linear(residue_dim, hidden)
        self.lig_proj = nn.Linear(lig_dim, hidden)
        self.attn = nn.MultiheadAttention(hidden, num_heads=4, batch_first=True)
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU())

    def forward(
        self,
        residue_hidden: Tensor,
        lig_hidden: Tensor,
        pocket_mask: Tensor | None = None,
    ) -> Tensor:
        # residue_hidden: [N, D], lig_hidden: [M, D]
        res = self.res_proj(residue_hidden).unsqueeze(0)
        lig = self.lig_proj(lig_hidden).unsqueeze(0)
        key_padding = None
        if pocket_mask is not None:
            key_padding = (~pocket_mask).unsqueeze(0)
        ctx, _ = self.attn(lig, res, res, key_padding_mask=key_padding)
        return self.out(ctx.squeeze(0).mean(dim=0))


class NAEGNNDockHead(nn.Module):
    """Predict rigid pose + optional distance map from NA-EGNN features."""

    def __init__(
        self,
        residue_dim: int = 100,
        vn_dim: int = 100,
        hidden: int = 128,
        predict_dist_map: bool = True,
    ):
        super().__init__()
        self.ligand_encoder = LigandAtomEncoder(hidden)
        self.vn_proj = nn.Sequential(nn.Linear(vn_dim, hidden), nn.SiLU())
        self.interaction = ProteinLigandInteraction(residue_dim, hidden, hidden)
        fusion_in = hidden * 2
        self.pose_mlp = nn.Sequential(
            nn.Linear(fusion_in, hidden),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.translation_head = nn.Linear(hidden, 3)
        self.quaternion_head = nn.Linear(hidden, 4)
        self.predict_dist_map = predict_dist_map
        if predict_dist_map:
            self.dist_bias = nn.Parameter(torch.zeros(1))
            self.dist_scale = nn.Parameter(torch.ones(1))

    def forward(
        self,
        residue_hidden: Tensor,
        residue_pos: Tensor,
        vn_hidden: Tensor,
        lig_coords_init: Tensor,
        pocket_mask: Tensor | None = None,
    ) -> DockHeadOutput:
        lig_hidden = self.ligand_encoder(lig_coords_init)
        interaction = self.interaction(residue_hidden, lig_hidden, pocket_mask)
        vn_ctx = self.vn_proj(vn_hidden.mean(dim=0) if vn_hidden.dim() == 2 else vn_hidden)
        fused = self.pose_mlp(torch.cat([interaction, vn_ctx], dim=-1))
        translation = self.translation_head(fused)
        quaternion = normalize_quaternion(self.quaternion_head(fused))
        pred_coords = apply_rigid_transform(lig_coords_init, translation, quaternion)

        if self.predict_dist_map:
            res_proj = self.interaction.res_proj(residue_hidden)
            lig_proj = self.interaction.lig_proj(lig_hidden)
            dist_logits = torch.cdist(res_proj, lig_proj, p=2)
            dist_map_pred = torch.sigmoid(self.dist_scale) * dist_logits + self.dist_bias
            dist_map_pred = dist_map_pred.clamp(0.0, 10.0)
        else:
            dist_map_pred = pairwise_distance_map(residue_pos, pred_coords)

        return DockHeadOutput(
            pred_coords=pred_coords,
            translation=translation,
            quaternion=quaternion,
            dist_map_pred=dist_map_pred,
            ligand_hidden=lig_hidden,
        )
