"""Tabular features for paper affinity protocol (frozen NA-EGNN + interaction blocks)."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from pocket_utils import esm_pocket_mean, ligand_centroid, select_pocket_indices


def esm_pocket_weighted(
    res_coords: np.ndarray,
    vn_pos: np.ndarray,
    seg_probs: np.ndarray,
    esm_per_residue: np.ndarray,
    *,
    radius: float = 8.0,
    prob_threshold: float = 0.3,
) -> np.ndarray:
    idx = select_pocket_indices(
        res_coords, vn_pos, seg_probs, radius=radius, prob_threshold=prob_threshold
    )
    if esm_per_residue.size == 0:
        return np.zeros((1280,), dtype=np.float32)
    if idx.size == 0:
        return esm_per_residue.mean(axis=0).astype(np.float32)
    weights = seg_probs[idx].astype(np.float64)
    weights = weights / max(weights.sum(), 1e-8)
    return (esm_per_residue[idx] * weights[:, None]).sum(axis=0).astype(np.float32)


def esm_pocket_contact_weighted(
    res_coords: np.ndarray,
    vn_pos: np.ndarray,
    seg_probs: np.ndarray,
    esm_per_residue: np.ndarray,
    ligand_coords: np.ndarray,
    *,
    radius: float = 8.0,
    prob_threshold: float = 0.3,
    contact_scale: float = 3.0,
) -> np.ndarray:
    idx = select_pocket_indices(
        res_coords, vn_pos, seg_probs, radius=radius, prob_threshold=prob_threshold
    )
    if esm_per_residue.size == 0:
        return np.zeros((1280,), dtype=np.float32)
    if idx.size == 0:
        return esm_per_residue.mean(axis=0).astype(np.float32)

    pocket_coords = res_coords[idx]
    if ligand_coords.size == 0:
        weights = seg_probs[idx]
    else:
        dists = np.linalg.norm(
            pocket_coords[:, None, :] - ligand_coords[None, :, :], axis=2
        ).min(axis=1)
        weights = np.exp(-dists / contact_scale) * seg_probs[idx]

    weights = weights.astype(np.float64)
    weights = weights / max(weights.sum(), 1e-8)
    return (esm_per_residue[idx] * weights[:, None]).sum(axis=0).astype(np.float32)


def protein_ligand_interaction_features(
    res_coords: np.ndarray,
    ligand_coords: np.ndarray,
    seg_probs: np.ndarray,
) -> np.ndarray:
    """Lightweight contact / distance descriptors (PLEC-inspired, no RDKit)."""
    if ligand_coords.size == 0 or res_coords.size == 0:
        return np.zeros((24,), dtype=np.float32)

    pair_dists = np.linalg.norm(
        res_coords[:, None, :] - ligand_coords[None, :, :], axis=2
    )
    min_res = pair_dists.min(axis=1)
    min_lig = pair_dists.min(axis=0)

    contact_w = seg_probs.astype(np.float64) * np.exp(-min_res / 2.5)
    w_sum = contact_w.sum() + 1e-8

    bins = [0.0, 2.5, 3.5, 4.5, 6.0, 8.0, 100.0]
    hist, _ = np.histogram(min_res, bins=bins)
    hist = hist.astype(np.float64) / max(len(min_res), 1)

    feats = [
        float(min_res.min()),
        float(min_res.mean()),
        float(np.median(min_res)),
        float((min_res < 3.5).sum()),
        float((min_res < 4.5).sum()),
        float((min_res < 6.0).sum()),
        float(contact_w.sum()),
        float((contact_w * min_res).sum() / w_sum),
        float(min_lig.min()),
        float(min_lig.mean()),
        float((min_lig < 4.0).sum()),
        float(seg_probs[min_res < 4.5].sum() if (min_res < 4.5).any() else 0.0),
    ]
    feats.extend(hist.tolist())
    return np.array(feats, dtype=np.float32)


def geo_features(sample: dict, *, radius: float = 8.0, prob_threshold: float = 0.3) -> np.ndarray:
    res_coords = sample["res_coords"]
    seg_probs = sample["seg_probs"]
    vn_pos = sample["vn_pos_top1"]
    ligand_coords = sample["ligand_coords"]

    idx = select_pocket_indices(
        res_coords, vn_pos, seg_probs, radius=radius, prob_threshold=prob_threshold
    )
    lig_cent = ligand_centroid(ligand_coords)
    vn_to_lig = float(np.linalg.norm(vn_pos - lig_cent))

    if idx.size > 0 and ligand_coords.size > 0:
        pocket_coords = res_coords[idx]
        min_lig = float(
            np.linalg.norm(
                pocket_coords[:, None, :] - ligand_coords[None, :, :], axis=2
            ).min()
        )
        mean_vn_dist = float(np.linalg.norm(pocket_coords - vn_pos, axis=1).mean())
    else:
        min_lig = vn_to_lig
        mean_vn_dist = 0.0

    return np.array(
        [
            vn_to_lig,
            min_lig,
            float(seg_probs.max()),
            float(idx.size),
            mean_vn_dist,
            float(seg_probs.mean()),
            float(sample["vn_confidence"].max() if sample["vn_confidence"].size else 0.0),
            float(np.linalg.norm(sample["vn_top1"])),
        ],
        dtype=np.float32,
    )


FEATURE_BLOCKS: Dict[str, str] = {
    "morgan": "ligand_fp",
    "esm_mean": "esm_mean",
    "esm_pocket_mean": "__esm_pocket_mean__",
    "esm_pocket_weighted": "__esm_pocket_weighted__",
    "esm_pocket_contact": "__esm_pocket_contact__",
    "vn_top1": "vn_top1",
    "pocket_weighted": "pocket_weighted",
    "vn_conf_weighted": "vn_conf_weighted",
    "residue_mean": "residue_mean",
    "geo": "__geo__",
    "interaction": "__interaction__",
}

# Paper Table: NA-EGNN + PLEC uses the full interaction recipe + PLEC block (see train_affinity_paper.py).
PAPER_AFFINITY_BLOCKS = list(FEATURE_BLOCKS.keys())


def enrich_sample(sample: dict, *, radius: float = 8.0, prob_threshold: float = 0.3) -> dict:
    sample = dict(sample)
    sample["__esm_pocket_mean__"] = esm_pocket_mean(
        sample["res_coords"],
        sample["vn_pos_top1"],
        sample["seg_probs"],
        sample["esm_per_residue"],
        radius=radius,
        prob_threshold=prob_threshold,
    )
    sample["__esm_pocket_weighted__"] = esm_pocket_weighted(
        sample["res_coords"],
        sample["vn_pos_top1"],
        sample["seg_probs"],
        sample["esm_per_residue"],
        radius=radius,
        prob_threshold=prob_threshold,
    )
    sample["__esm_pocket_contact__"] = esm_pocket_contact_weighted(
        sample["res_coords"],
        sample["vn_pos_top1"],
        sample["seg_probs"],
        sample["esm_per_residue"],
        sample["ligand_coords"],
        radius=radius,
        prob_threshold=prob_threshold,
    )
    sample["__geo__"] = geo_features(
        sample, radius=radius, prob_threshold=prob_threshold
    )
    sample["__interaction__"] = protein_ligand_interaction_features(
        sample["res_coords"],
        sample["ligand_coords"],
        sample["seg_probs"],
    )
    return sample


def build_feature_matrix(
    samples: List[dict],
    blocks: List[str],
    *,
    radius: float = 8.0,
    prob_threshold: float = 0.3,
) -> np.ndarray:
    rows = []
    for raw in samples:
        sample = enrich_sample(raw, radius=radius, prob_threshold=prob_threshold)
        chunks = []
        for block in blocks:
            key = FEATURE_BLOCKS[block]
            chunks.append(sample[key] if key.startswith("__") else sample[key])
        rows.append(np.concatenate(chunks, axis=0).astype(np.float32))
    return np.stack(rows, axis=0)