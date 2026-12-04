"""Unified docking search-box representation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class PocketBox:
    """Axis-aligned Vina-style search box."""

    method: str
    protein_id: str
    center: np.ndarray  # shape (3,)
    size: Tuple[float, float, float] = (20.0, 20.0, 20.0)
    confidence: Optional[float] = None
    meta: Optional[str] = None

    def contains_point(self, point: np.ndarray) -> bool:
        half = np.array(self.size, dtype=float) / 2.0
        delta = np.abs(point.astype(float) - self.center.astype(float))
        return bool(np.all(delta <= half))

    def as_dict(self) -> dict:
        return {
            "method": self.method,
            "protein_id": self.protein_id,
            "center_x": float(self.center[0]),
            "center_y": float(self.center[1]),
            "center_z": float(self.center[2]),
            "size_x": float(self.size[0]),
            "size_y": float(self.size[1]),
            "size_z": float(self.size[2]),
            "confidence": self.confidence,
            "meta": self.meta,
        }
