"""PLEC-inspired protein–ligand contact fingerprints (paper affinity protocol)."""

from __future__ import annotations

import numpy as np

from pocket_utils import select_pocket_indices


def _shell_hist(
    distances: np.ndarray,
    edges: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    if distances.size == 0:
        return np.zeros((len(edges) - 1,) * 2, dtype=np.float32).ravel()[: len(edges) - 1]

    hist_u = np.zeros(len(edges) - 1, dtype=np.float64)
    hist_w = np.zeros(len(edges) - 1, dtype=np.float64)
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        mask = (distances >= lo) & (distances < hi)
        hist_u[i] = mask.sum()
        if weights is None:
            hist_w[i] = distances[mask].sum() if mask.any() else 0.0
        else:
            hist_w[i] = weights[mask].sum() if mask.any() else 0.0
    denom = max(len(distances), 1)
    return np.concatenate(
        [(hist_u / denom).astype(np.float32), (hist_w / max(hist_w.sum(), 1e-8)).astype(np.float32)],
        axis=0,
    )


def plec_contact_fingerprint(
    sample: dict,
    *,
    radius: float = 8.0,
    prob_threshold: float = 0.25,
) -> np.ndarray:
    """Multi-shell contact statistics + contact-weighted NA-EGNN residue pooling."""
    res_coords = sample["res_coords"]
    ligand_coords = sample["ligand_coords"]
    seg_probs = sample["seg_probs"]
    residue_hidden = sample.get("residue_hidden")
    vn_pos = sample["vn_pos_top1"]

    edges = np.array([0.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.0, 12.0], dtype=np.float64)

    if ligand_coords.size == 0 or res_coords.size == 0:
        return np.zeros((plec_dim(),), dtype=np.float32)

    idx = select_pocket_indices(
        res_coords, vn_pos, seg_probs, radius=radius, prob_threshold=prob_threshold
    )
    if idx.size == 0:
        idx = np.arange(res_coords.shape[0])

    pocket_coords = res_coords[idx]
    pocket_probs = seg_probs[idx].astype(np.float64)
    pocket_probs = pocket_probs / max(pocket_probs.sum(), 1e-8)

    pair_d = np.linalg.norm(
        pocket_coords[:, None, :] - ligand_coords[None, :, :], axis=2
    )
    flat_d = pair_d.ravel()
    flat_w = np.repeat(pocket_probs, ligand_coords.shape[0])
    shell = _shell_hist(flat_d, edges, flat_w)

    min_res = pair_d.min(axis=1)
    min_lig = pair_d.min(axis=0)
    res_shell = _shell_hist(min_res, edges, pocket_probs)
    lig_shell = _shell_hist(min_lig, edges, None)

    if residue_hidden is not None and residue_hidden.ndim == 2:
        global_min = np.linalg.norm(
            res_coords[:, None, :] - ligand_coords[None, :, :], axis=2
        ).min(axis=1)
        w = np.exp(-global_min / 3.0) * seg_probs.astype(np.float64)
        w = w / max(w.sum(), 1e-8)
        pooled = (residue_hidden * w[:, None]).sum(axis=0).astype(np.float32)
    else:
        pooled = sample["residue_mean"].astype(np.float32)

    stats = np.array(
        [
            float(min_res.min()),
            float(np.percentile(min_res, 25)),
            float(np.percentile(min_res, 50)),
            float(np.percentile(min_res, 75)),
            float((min_res < 3.5).mean()),
            float((min_res < 4.5).mean()),
            float((min_lig < 4.0).mean()),
            float(pair_d.min()),
            float(np.linalg.norm(vn_pos - ligand_coords.mean(axis=0))),
        ],
        dtype=np.float32,
    )
    return np.concatenate([shell, res_shell, lig_shell, pooled, stats], axis=0).astype(np.float32)


def plec_dim() -> int:
    return 157