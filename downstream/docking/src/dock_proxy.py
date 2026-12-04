"""Rigid-body docking proxy without external docking binaries."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def _random_rotation_matrices(n: int, seed: int = 0) -> np.ndarray:
    """Sample ``n`` uniform SO(3) rotation matrices via random quaternions."""
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    mats = np.empty((n, 3, 3), dtype=float)
    mats[:, 0, 0] = 1 - 2 * (y * y + z * z)
    mats[:, 0, 1] = 2 * (x * y - z * w)
    mats[:, 0, 2] = 2 * (x * z + y * w)
    mats[:, 1, 0] = 2 * (x * y + z * w)
    mats[:, 1, 1] = 1 - 2 * (x * x + z * z)
    mats[:, 1, 2] = 2 * (y * z - x * w)
    mats[:, 2, 0] = 2 * (x * z - y * w)
    mats[:, 2, 1] = 2 * (y * z + x * w)
    mats[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return mats


def heavy_atom_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch for RMSD: {a.shape} vs {b.shape}")
    diff = a.astype(float) - b.astype(float)
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def rigid_dock_proxy_rmsd(
    ref_coords: np.ndarray,
    pocket_center: np.ndarray,
    n_rotations: int = 128,
    seed: int = 0,
) -> float:
    """Best RMSD after translating crystal ligand centroid to ``pocket_center``.

    Internal ligand geometry is preserved; rotations around ``pocket_center`` are
    sampled uniformly.  When ``pocket_center`` equals the crystal centroid, RMSD
    can reach 0.  This proxy correlates with full Vina success when the primary
    bottleneck is pocket localization rather than torsion sampling.
    """
    ref = np.asarray(ref_coords, dtype=float)
    if ref.shape[0] == 0:
        return float("nan")
    center = pocket_center.astype(float)
    ref_cent = ref.mean(axis=0)
    lig = ref - ref_cent

    best = float("inf")
    # Identity rotation (exact when pocket center matches ligand centroid)
    pose = lig + center
    best = min(best, heavy_atom_rmsd(pose, ref))

    for rot in _random_rotation_matrices(n_rotations, seed=seed):
        pose = lig @ rot.T + center
        best = min(best, heavy_atom_rmsd(pose, ref))
    return best


def ligand_centroid(coords: np.ndarray) -> np.ndarray:
    coords = np.asarray(coords, dtype=float)
    return coords.mean(axis=0)


def center_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))
