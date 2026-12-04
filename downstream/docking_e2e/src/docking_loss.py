"""Losses for NA-EGNN end-to-end docking."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from pose_utils import kabsch_rmsd, pairwise_distance_map


@dataclass
class DockingLossOutput:
    total: Tensor
    pose_rmsd: Tensor
    dist_map: Tensor
    pocket: Tensor


class DockingLoss(torch.nn.Module):
    def __init__(
        self,
        pose_weight: float = 1.0,
        dist_map_weight: float = 0.5,
        pocket_weight: float = 0.0,
    ):
        super().__init__()
        self.pose_weight = pose_weight
        self.dist_map_weight = dist_map_weight
        self.pocket_weight = pocket_weight

    def forward(
        self,
        pred_coords: Tensor,
        gt_coords: Tensor,
        dist_map_pred: Tensor,
        residue_pos: Tensor,
        pocket_loss: Tensor | None = None,
    ) -> DockingLossOutput:
        pose_rmsd = kabsch_rmsd(pred_coords, gt_coords)
        gt_dist = pairwise_distance_map(residue_pos, gt_coords)
        dist_loss = F.mse_loss(dist_map_pred, gt_dist)
        pocket = pocket_loss if pocket_loss is not None else pred_coords.new_tensor(0.0)
        total = (
            self.pose_weight * pose_rmsd
            + self.dist_map_weight * dist_loss
            + self.pocket_weight * pocket
        )
        return DockingLossOutput(
            total=total,
            pose_rmsd=pose_rmsd.detach(),
            dist_map=dist_loss.detach(),
            pocket=pocket.detach() if isinstance(pocket, Tensor) else pocket,
        )
