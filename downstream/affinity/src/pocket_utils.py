"""Pocket residue selection from NA-EGNN outputs."""

from __future__ import annotations

import numpy as np


def select_pocket_indices(
    res_coords: np.ndarray,
    vn_pos: np.ndarray,
    seg_probs: np.ndarray,
    *,
    radius: float = 8.0,
    prob_threshold: float = 0.3,
    top_k: int = 48,
    fallback_k: int = 16,
) -> np.ndarray:
    """Return indices of residues in the predicted binding pocket."""
    n = len(seg_probs)
    if n == 0:
        return np.zeros((0,), dtype=np.int64)

    dist = np.linalg.norm(res_coords - vn_pos.reshape(1, 3), axis=1)
    mask = (dist < radius) | (seg_probs >= prob_threshold)
    idx = np.where(mask)[0]

    if idx.size == 0:
        k = min(fallback_k, n)
        idx = np.argsort(-seg_probs)[:k]
    elif idx.size > top_k:
        order = np.argsort(-seg_probs[idx])[:top_k]
        idx = idx[order]
    return idx.astype(np.int64)


def ligand_centroid(ligand_coords: np.ndarray) -> np.ndarray:
    if ligand_coords.size == 0:
        return np.zeros(3, dtype=np.float32)
    return ligand_coords.mean(axis=0).astype(np.float32)


def esm_pocket_mean(
    res_coords: np.ndarray,
    vn_pos: np.ndarray,
    seg_probs: np.ndarray,
    esm_per_residue: np.ndarray,
    *,
    radius: float = 8.0,
    prob_threshold: float = 0.3,
) -> np.ndarray:
    """Mean ESM-2 vector over NA-EGNN predicted pocket residues."""
    idx = select_pocket_indices(
        res_coords,
        vn_pos,
        seg_probs,
        radius=radius,
        prob_threshold=prob_threshold,
    )
    if esm_per_residue.size == 0:
        return np.zeros((1280,), dtype=np.float32)
    if idx.size == 0:
        return esm_per_residue.mean(axis=0).astype(np.float32)
    return esm_per_residue[idx].mean(axis=0).astype(np.float32)
