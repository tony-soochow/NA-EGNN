"""Neighborhood-adaptive attention (NaAtt) for NA-EGNN.

NaAtt uses neighborhood mean and variance together with spatial distance to
produce adaptive attention weights (paper Eqs. 1--4). It is used for
residue→residue, residue→virtual-node, and virtual-node→residue stages when
the corresponding ``*_attention_type`` is ``naatt``.

``EdgeConditionedAttention`` is an optional atom→atom alternative when RBF edge
features are enabled (``atom_atom_attention_type=edge``).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .utils import ExpNormalSmearing, _inv_softplus


def _grouped_softmax(logits: Tensor, index: Tensor, num_nodes: int) -> Tensor:
    """Numerically-stable softmax grouped by *index*."""
    max_val = logits.new_full((num_nodes,), float("-inf"))
    max_val.scatter_reduce_(0, index, logits, reduce="amax", include_self=False)
    shifted = (logits - max_val[index]).exp()
    denom = logits.new_zeros(num_nodes)
    denom.scatter_add_(0, index, shifted)
    return shifted / (denom[index] + 1e-16)


class NeighborhoodAdaptiveAttention(nn.Module):
    """Neighborhood-adaptive attention (NaAtt).

    Incorporates per-neighborhood mean and variance of source features and
    spatial proximity between source and target nodes. Supports multi-head
    attention with learnable feature and spatial temperatures.
    """

    def __init__(
        self,
        feature_dim: int,
        num_heads: int = 4,
        feat_temperature_init: float = 1.0,
        spatial_temperature_init: float = 1.0,
        dropout: float = 0.0,
        use_feature_proj: bool = True,
    ):
        super().__init__()
        if feature_dim % num_heads != 0:
            raise ValueError(
                f"feature_dim ({feature_dim}) must be divisible by "
                f"num_heads ({num_heads})"
            )
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads

        self.proj = (
            nn.Linear(feature_dim, feature_dim) if use_feature_proj else nn.Identity()
        )
        self.raw_feat_temps = nn.Parameter(
            torch.full((num_heads,), _inv_softplus(feat_temperature_init))
        )
        self.raw_spatial_temps = nn.Parameter(
            torch.full((num_heads,), _inv_softplus(spatial_temperature_init))
        )
        self.attn_drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        x_source: Tensor,
        pos_source: Tensor,
        pos_target: Tensor,
        edge_index: Tensor,
        num_target_nodes: int,
    ) -> Tensor:
        src_idx = edge_index[0]
        dst_idx = edge_index[1]
        E = src_idx.shape[0]
        H = self.num_heads
        d = self.head_dim

        x_proj = self.proj(x_source).view(-1, H, d)
        x_edge = x_proj[src_idx]

        idx3 = dst_idx.view(E, 1, 1).expand(E, H, d)

        sum_x = x_edge.new_zeros(num_target_nodes, H, d)
        sum_x.scatter_add_(0, idx3, x_edge)
        sum_x2 = x_edge.new_zeros(num_target_nodes, H, d)
        sum_x2.scatter_add_(0, idx3, x_edge.square())

        cnt = x_edge.new_zeros(num_target_nodes, 1, 1)
        cnt.scatter_add_(0, dst_idx.view(E, 1, 1), x_edge.new_ones(E, 1, 1))
        cnt = cnt.clamp(min=1)

        mu = sum_x / cnt
        sigma2 = (sum_x2 / cnt - mu.square()).clamp(min=1e-6)

        mu_e = mu[dst_idx]
        sigma2_e = sigma2[dst_idx]

        diff_sq_sum = (x_edge - mu_e).square().sum(dim=-1)
        sigma2_sum = sigma2_e.sum(dim=-1).clamp(min=1e-6)

        feat_t = F.softplus(self.raw_feat_temps).unsqueeze(0)
        feat_score = -diff_sq_sum / (2.0 * feat_t * sigma2_sum + 1e-8)

        pos_diff = pos_source[src_idx] - pos_target[dst_idx]
        dist_sq = pos_diff.square().sum(dim=-1, keepdim=True)

        spatial_t = F.softplus(self.raw_spatial_temps).unsqueeze(0)
        spatial_score = -dist_sq / (2.0 * spatial_t + 1e-8)

        log_attn = (feat_score + spatial_score).mean(dim=-1)
        attn = _grouped_softmax(log_attn, dst_idx, num_target_nodes)
        return self.attn_drop(attn)


# Paper shorthand (used in docs / figures).
NaAtt = NeighborhoodAdaptiveAttention

# Deprecated aliases kept for reading very old local pickles only.
GaussianDynamicAttention = NeighborhoodAdaptiveAttention


class EdgeConditionedAttention(nn.Module):
    """Optional atom→atom edge attention when RBF encodings are enabled."""

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        n_rbf: int = 32,
        cutoff: float = 5.0,
        num_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert node_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = node_dim // num_heads

        self.W_q = nn.Linear(node_dim, node_dim)
        self.W_k = nn.Linear(node_dim, node_dim)
        self.W_e = nn.Linear(n_rbf + edge_dim, node_dim)
        self.rbf = ExpNormalSmearing(cutoff=cutoff, n_rbf=n_rbf)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        x: Tensor,
        pos: Tensor,
        edge_index: Tensor,
        edge_emb: Tensor = None,
    ) -> Tensor:
        src, dst = edge_index
        H, d = self.num_heads, self.head_dim

        q = self.W_q(x[dst]).view(-1, H, d)
        k = self.W_k(x[src]).view(-1, H, d)

        dist = (pos[src] - pos[dst]).norm(dim=-1)
        rbf = self.rbf(dist)
        e_in = torch.cat([rbf, edge_emb], dim=-1) if edge_emb is not None else rbf
        e = self.W_e(e_in).view(-1, H, d)

        logits = (q * k * e).sum(dim=-1)

        deg = x.new_zeros(x.shape[0])
        deg.scatter_add_(0, dst, x.new_ones(dst.shape[0]))
        scale = torch.sqrt(deg[dst].clamp(min=1)).unsqueeze(-1) / math.sqrt(d)
        logits = logits * scale

        logits = logits.mean(dim=-1)
        attn = _grouped_softmax(logits, dst, x.shape[0])
        return self.drop(attn)