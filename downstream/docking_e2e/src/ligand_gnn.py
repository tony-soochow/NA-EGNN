"""Lightweight ligand atom message passing."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.nn import radius_graph


class LigandGNN(nn.Module):
    def __init__(self, hidden: int = 128, cutoff: float = 4.0):
        super().__init__()
        self.cutoff = cutoff
        self.node_mlp = nn.Sequential(
            nn.Linear(3, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden * 2 + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU())

    def forward(self, coords: Tensor) -> Tensor:
        n = coords.shape[0]
        h = self.node_mlp(coords)
        if n <= 1:
            return self.out(h)
        edge_index = radius_graph(coords, r=self.cutoff, loop=False)
        row, col = edge_index
        dist = (coords[row] - coords[col]).norm(dim=-1, keepdim=True)
        msg = self.edge_mlp(torch.cat([h[row], h[col], dist], dim=-1))
        agg = torch.zeros_like(h)
        agg.index_add_(0, row, msg)
        deg = torch.bincount(row, minlength=n).clamp(min=1).float().unsqueeze(-1)
        return self.out(h + agg / deg)
