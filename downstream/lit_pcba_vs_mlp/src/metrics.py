"""Virtual screening enrichment metrics (lower score = better active rank)."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


def _validate_labels(labels: np.ndarray) -> Tuple[int, int]:
    labels = np.asarray(labels, dtype=int)
    n_active = int(labels.sum())
    n_total = int(labels.size)
    if n_active == 0 or n_active == n_total:
        raise ValueError(f"Need both actives and inactives, got {n_active}/{n_total}")
    return n_active, n_total


def enrichment_factor(scores: Sequence[float], labels: Sequence[int], fraction: float) -> float:
    scores_arr = np.asarray(scores, dtype=float)
    labels_arr = np.asarray(labels, dtype=int)
    n_active, n_total = _validate_labels(labels_arr)
    k = max(1, int(math.ceil(n_total * fraction / 100.0)))
    order = np.argsort(scores_arr)
    top_labels = labels_arr[order[:k]]
    observed = float(top_labels.sum())
    expected = n_active * fraction / 100.0
    if expected <= 0:
        return float("nan")
    return observed / expected


def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    scores_arr = np.asarray(scores, dtype=float)
    labels_arr = np.asarray(labels, dtype=int)
    n_active, n_total = _validate_labels(labels_arr)
    n_decoy = n_total - n_active
    order = np.argsort(scores_arr)
    tp = fp = 0
    prev_tpr = prev_fpr = 0.0
    auc = 0.0
    for label in labels_arr[order]:
        if label == 1:
            tp += 1
        else:
            fp += 1
        tpr = tp / n_active
        fpr = fp / n_decoy
        auc += (fpr - prev_fpr) * (tpr + prev_tpr) / 2.0
        prev_tpr, prev_fpr = tpr, fpr
    return float(auc)


def bedroc(scores: Sequence[float], labels: Sequence[int], alpha: float = 20.0) -> float:
    scores_arr = np.asarray(scores, dtype=float)
    labels_arr = np.asarray(labels, dtype=int)
    n_active, n_total = _validate_labels(labels_arr)
    order = np.argsort(scores_arr)
    ranks = np.empty(n_total, dtype=float)
    ranks[order] = np.arange(1, n_total + 1)
    active_ranks = ranks[labels_arr == 1]
    if active_ranks.size == 0:
        return float("nan")
    denom = n_active * (1.0 - math.exp(-alpha / n_total)) / (1.0 - math.exp(-alpha))
    if denom <= 0:
        return float("nan")
    num = float(np.sum(np.exp(-alpha * active_ranks / n_total)))
    return num / denom