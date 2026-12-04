"""Optional distance-map coordinate refinement at inference."""

from __future__ import annotations

import torch
from torch import Tensor


def refine_coords_from_distance_map(
    coords_init: Tensor,
    dist_map_pred: Tensor,
    residue_pos: Tensor,
    *,
    pocket_mask: Tensor | None = None,
    steps: int = 200,
    lr: float = 0.02,
    clip_dist: float = 10.0,
    patience: int = 30,
    min_delta: float = 1e-4,
) -> Tensor:
    """Optimize ligand coords to match predicted protein-ligand distance map."""
    if coords_init.numel() == 0 or residue_pos.numel() == 0 or steps <= 0:
        return coords_init

    res = residue_pos
    target = dist_map_pred.detach()
    if pocket_mask is not None and pocket_mask.any():
        res = res[pocket_mask]
        target = target[pocket_mask]

    x = coords_init.detach().clone().requires_grad_(True)
    intra = torch.cdist(coords_init.detach(), coords_init.detach()).detach()
    opt = torch.optim.Adam([x], lr=lr)

    def _loss_at(coords: Tensor) -> float:
        pred = torch.cdist(res, coords).clamp(max=clip_dist)
        inter_loss = torch.nn.functional.mse_loss(pred, target)
        intra_pred = torch.cdist(coords, coords)
        intra_loss = torch.nn.functional.l1_loss(intra_pred, intra)
        return float((inter_loss + 0.05 * intra_loss).detach())

    init_loss = _loss_at(coords_init.detach())
    best_x = coords_init.detach().clone()
    best_loss = init_loss
    stale = 0
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        pred = torch.cdist(res, x).clamp(max=clip_dist)
        inter_loss = torch.nn.functional.mse_loss(pred, target)
        intra_pred = torch.cdist(x, x)
        intra_loss = torch.nn.functional.l1_loss(intra_pred, intra)
        loss = inter_loss + 0.05 * intra_loss
        loss.backward()
        opt.step()

        loss_val = float(loss.detach())
        if loss_val + min_delta < best_loss:
            best_loss = loss_val
            best_x = x.detach().clone()
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    return best_x
