"""SE(3) pose utilities for end-to-end docking."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor


def normalize_quaternion(q: Tensor) -> Tensor:
    return q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def quaternion_to_matrix(q: Tensor) -> Tensor:
    """Unit quaternion ``[*, 4]`` (w, x, y, z) → rotation matrix ``[*, 3, 3]``."""
    q = normalize_quaternion(q)
    w, x, y, z = q.unbind(-1)
    ww, xx, yy, zz = w * w, x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z
    row0 = torch.stack([ww + xx - yy - zz, 2 * (xy - wz), 2 * (xz + wy)], dim=-1)
    row1 = torch.stack([2 * (xy + wz), ww - xx + yy - zz, 2 * (yz - wx)], dim=-1)
    row2 = torch.stack([2 * (xz - wy), 2 * (yz + wx), ww - xx - yy + zz], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def apply_rigid_transform(coords: Tensor, translation: Tensor, quaternion: Tensor) -> Tensor:
    """Apply ``R @ coords + t`` to ligand coordinates ``[M, 3]``."""
    rot = quaternion_to_matrix(quaternion)
    if coords.dim() == 2:
        return coords @ rot.transpose(-1, -2) + translation
    return coords @ rot.transpose(-1, -2) + translation.unsqueeze(-2)


def random_rigid_transform(
    n_atoms: int,
    max_trans: float = 5.0,
    device: torch.device | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Sample random rotation + translation for data augmentation."""
    q_raw = torch.randn(4, device=device)
    q = normalize_quaternion(q_raw)
    t = torch.empty(3, device=device).uniform_(-max_trans, max_trans)
    coords = torch.zeros(n_atoms, 3, device=device)
    return apply_rigid_transform(coords, t, q), t, q


def kabsch_rmsd(pred: Tensor, target: Tensor) -> Tensor:
    """Aligned heavy-atom RMSD between two ``[M, 3]`` coordinate sets."""
    if pred.numel() == 0 or target.numel() == 0:
        return pred.new_tensor(float("inf"))
    pred_c = pred - pred.mean(dim=0, keepdim=True)
    tgt_c = target - target.mean(dim=0, keepdim=True)
    h = pred_c.transpose(0, 1) @ tgt_c
    u, _, vt = torch.linalg.svd(h)
    rot = vt.transpose(0, 1) @ u.transpose(0, 1)
    if torch.det(rot) < 0:
        vt = vt.clone()
        vt[-1] *= -1
        rot = vt.transpose(0, 1) @ u.transpose(0, 1)
    aligned = pred_c @ rot
    diff = aligned - tgt_c
    return torch.sqrt((diff * diff).sum() / pred.shape[0])


def pairwise_distance_map(a: Tensor, b: Tensor, clip: float = 10.0) -> Tensor:
    """Residue-ligand distance map ``[N, M]``, clipped."""
    diff = a[:, None, :] - b[None, :, :]
    dist = torch.linalg.norm(diff, dim=-1)
    return dist.clamp(max=clip)


def numpy_kabsch_rmsd(pred: np.ndarray, target: np.ndarray) -> float:
    return float(kabsch_rmsd(torch.from_numpy(pred).float(), torch.from_numpy(target).float()))


def numpy_ligand_centroid_distance(pred: np.ndarray, target: np.ndarray) -> float:
    """Euclidean distance between ligand centroids (same protein-aligned frame)."""
    if pred.size == 0 or target.size == 0:
        return float("inf")
    return float(np.linalg.norm(pred.mean(axis=0) - target.mean(axis=0)))


def clamped_rigid_pose(
    init: Tensor,
    translation: Tensor,
    quaternion: Tensor,
    max_trans: float = 8.0,
) -> Tensor:
    """Apply head rigid transform with translation clamped to blind-docking box scale."""
    t = translation.clamp(-max_trans, max_trans)
    return apply_rigid_transform(init, t, quaternion)
