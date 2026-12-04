"""Shared utility modules for NA-EGNN."""

import math

import torch
import torch.nn as nn
from torch import Tensor


class CoorsNorm(nn.Module):
    """Normalize coordinate directions with learnable scale."""

    def __init__(self, eps: float = 1e-8, scale_init: float = 1e-2):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(1) * scale_init)

    def forward(self, coors: Tensor) -> Tensor:
        norm = coors.norm(dim=-1, keepdim=True).clamp(min=self.eps)
        return coors / norm * self.scale


class CosineCutoff(nn.Module):
    """Smooth cosine cutoff that decays to zero at the cutoff radius."""

    def __init__(self, cutoff: float):
        super().__init__()
        self.cutoff = cutoff

    def forward(self, distances: Tensor) -> Tensor:
        result = 0.5 * (torch.cos(distances * math.pi / self.cutoff) + 1.0)
        return result * (distances < self.cutoff).float()


class ExpNormalSmearing(nn.Module):
    """Exponential-normal radial basis functions.

    Gaussian kernels with exponentially-spaced centers provide higher
    resolution at short distances where chemical interactions dominate.
    """

    def __init__(
        self, cutoff: float = 5.0, n_rbf: int = 32, trainable: bool = False
    ):
        super().__init__()
        self.n_rbf = n_rbf
        self.cutoff_fn = CosineCutoff(cutoff)
        self.alpha = 5.0 / cutoff

        start_value = torch.exp(torch.scalar_tensor(-cutoff))
        means = torch.linspace(start_value, 1.0, n_rbf)
        betas = torch.full((n_rbf,), (2 / n_rbf * (1 - start_value)) ** -2)

        if trainable:
            self.means = nn.Parameter(means)
            self.betas = nn.Parameter(betas)
        else:
            self.register_buffer("means", means)
            self.register_buffer("betas", betas)

    def forward(self, dist: Tensor) -> Tensor:
        if dist.dim() == 2:
            dist = dist.squeeze(-1)
        dist = dist.unsqueeze(-1)
        return self.cutoff_fn(dist) * torch.exp(
            -self.betas * (torch.exp(self.alpha * (-dist)) - self.means) ** 2
        )


def _inv_softplus(x: float) -> float:
    """Inverse of softplus so that ``F.softplus(result) ≈ x``."""
    if x <= 0:
        raise ValueError("Value must be positive")
    return math.log(math.exp(x) - 1.0)
