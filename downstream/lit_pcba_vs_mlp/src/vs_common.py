"""Shared types and splits for LIT-PCBA VS."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass
class VSSample:
    target: str
    ligand_path: str
    label: int
    ligand_fp: np.ndarray
    protein_vec: np.ndarray


def load_protein_npz(features_root: Path, target: str) -> Dict[str, np.ndarray]:
    path = features_root / target / "protein.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing protein features: {path}")
    return dict(np.load(path))


def split_stratified_holdout(
    samples: List[VSSample],
    test_fraction: float = 0.2,
    seed: int = 3407,
) -> Tuple[List[VSSample], List[VSSample]]:
    rng = np.random.default_rng(seed)
    by_target: Dict[str, List[VSSample]] = {}
    for s in samples:
        by_target.setdefault(s.target, []).append(s)
    train, test = [], []
    for group in by_target.values():
        act = [s for s in group if s.label == 1]
        dec = [s for s in group if s.label == 0]
        rng.shuffle(act)
        rng.shuffle(dec)
        na = max(1, int(len(act) * test_fraction))
        nd = max(1, int(len(dec) * test_fraction))
        test.extend(act[:na])
        test.extend(dec[:nd])
        train.extend(act[na:])
        train.extend(dec[nd:])
    return train, test