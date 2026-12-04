"""E(n)-equivariant message passing layers for NA-EGNN."""

from typing import Tuple, Union

import torch
import torch.nn as nn
import torch_geometric
from torch import Tensor
from torch_geometric.nn import Aggregation, MeanAggregation, MessagePassing, SumAggregation
from torch_geometric.typing import Adj, OptPairTensor, OptTensor

from .utils import CoorsNorm, ExpNormalSmearing


class EGNNLayer(MessagePassing):
    """E(n)-equivariant message passing layer with scalar distance encoding."""

    def __init__(
        self,
        node_features: int,
        edge_features: int,
        hidden_features: int,
        out_features: int,
        act: nn.Module,
        dropout: float = 0.5,
        node_aggr: Aggregation = SumAggregation,
        cord_aggr: Aggregation = MeanAggregation,
        residual: bool = True,
        update_coords: bool = True,
        norm_coords: bool = True,
        norm_coors_scale_init: float = 1e-2,
        norm_feats: bool = True,
        initialization_gain: float = 1,
        return_pos: bool = True,
    ):
        super().__init__(aggr=None)
        self.node_aggr = node_aggr()
        self.cord_aggr = cord_aggr()
        self.residual = residual
        self.update_coords = update_coords
        self.act = act
        self.initialization_gain = initialization_gain
        self.return_pos = return_pos

        if (node_features != out_features) and residual:
            raise ValueError(
                "Residual connections require node_features == out_features."
            )

        self.message_net = nn.Sequential(
            nn.Linear(2 * node_features + edge_features, hidden_features),
            nn.Dropout(dropout),
            act(),
            nn.Linear(hidden_features, hidden_features),
        )
        self.update_net = nn.Sequential(
            nn.Linear(node_features + hidden_features, hidden_features),
            nn.Dropout(dropout),
            act(),
            nn.Linear(hidden_features, out_features),
        )
        self.pos_net = nn.Sequential(
            nn.Linear(hidden_features, hidden_features),
            nn.Dropout(dropout),
            act(),
            nn.Linear(hidden_features, 1),
        )
        self.node_norm = (
            torch_geometric.nn.norm.LayerNorm(node_features)
            if norm_feats
            else nn.Identity()
        )
        self.coors_norm = (
            CoorsNorm(scale_init=norm_coors_scale_init)
            if norm_coords
            else nn.Identity()
        )
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            act_cls = getattr(self.act, "func", self.act) if callable(self.act) else self.act
            is_selu = isinstance(act_cls, type) and issubclass(act_cls, nn.SELU)
            if not is_selu and callable(act_cls):
                try:
                    is_selu = isinstance(act_cls(), nn.SELU)
                except Exception:
                    pass
            if is_selu:
                nn.init.kaiming_normal_(
                    module.weight, nonlinearity="linear", mode="fan_in"
                )
            else:
                nn.init.xavier_normal_(
                    module.weight, gain=self.initialization_gain
                )
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        x: Union[Tensor, OptPairTensor],
        pos: Union[Tensor, OptPairTensor],
        edge_index: Adj,
        edge_weight: OptTensor = None,
        edge_attr: OptPairTensor = None,
    ):
        if self.residual:
            residual = x if isinstance(x, Tensor) else x[1]
        x_dest, pos = self.propagate(
            edge_index, x=x, pos=pos, edge_attr=edge_attr, edge_weight=edge_weight
        )
        if self.residual:
            x_dest = x_dest + residual
        return (x_dest, pos) if self.return_pos else x_dest

    def message(self, x_i, x_j, pos_i, pos_j, edge_weight=None):
        pos_dir = pos_i - pos_j
        dist = torch.norm(pos_dir, dim=-1, keepdim=True)
        inp = torch.cat([self.node_norm(x_i), self.node_norm(x_j), dist], dim=-1)
        node_message = self.message_net(inp)
        pos_message = self.coors_norm(pos_dir) * self.pos_net(node_message)
        if edge_weight is not None:
            node_message = node_message * edge_weight.unsqueeze(-1)
            pos_message = pos_message * edge_weight.unsqueeze(-1)
        return node_message, pos_message

    def aggregate(
        self,
        inputs: Tuple[Tensor, Tensor],
        index: Tensor,
        ptr: Tensor = None,
        dim_size: int = None,
    ) -> Tensor:
        node_message, pos_message = inputs
        return (
            self.node_aggr(node_message, index, ptr, dim_size),
            self.cord_aggr(pos_message, index, ptr, dim_size),
        )

    def update(self, message, x, pos):
        node_message, pos_message = message
        x_, pos_ = (x, pos) if isinstance(x, Tensor) else (x[1], pos[1])
        inp = torch.cat((x_, node_message), dim=-1)
        x_new = self.update_net(inp)
        pos_new = pos_ + pos_message if self.update_coords else pos
        return x_new, pos_new


class EnhancedEGNNLayer(MessagePassing):
    """E(n)-equivariant message passing with RBF distance encoding.

    Drop-in upgrade over :class:`EGNNLayer`: the raw scalar distance is
    replaced by radial basis function features, and an optional ``edge_emb``
    input allows persistent edge state to flow into messages.
    """

    def __init__(
        self,
        node_features: int,
        hidden_features: int,
        out_features: int,
        act: nn.Module,
        n_rbf: int = 32,
        cutoff: float = 5.0,
        edge_dim: int = 0,
        dropout: float = 0.1,
        node_aggr: Aggregation = SumAggregation,
        cord_aggr: Aggregation = MeanAggregation,
        residual: bool = True,
        update_coords: bool = True,
        norm_coords: bool = True,
        norm_coors_scale_init: float = 1e-2,
        norm_feats: bool = True,
        initialization_gain: float = 1,
        return_pos: bool = True,
    ):
        super().__init__(aggr=None)
        self.node_aggr = node_aggr()
        self.cord_aggr = cord_aggr()
        self.residual = residual
        self.update_coords = update_coords
        self.act = act
        self.initialization_gain = initialization_gain
        self.return_pos = return_pos

        if (node_features != out_features) and residual:
            raise ValueError(
                "Residual connections require node_features == out_features."
            )

        self.rbf = ExpNormalSmearing(cutoff=cutoff, n_rbf=n_rbf)

        msg_in = 2 * node_features + n_rbf + edge_dim
        self.message_net = nn.Sequential(
            nn.Linear(msg_in, hidden_features),
            nn.Dropout(dropout),
            act(),
            nn.Linear(hidden_features, hidden_features),
        )
        self.update_net = nn.Sequential(
            nn.Linear(node_features + hidden_features, hidden_features),
            nn.Dropout(dropout),
            act(),
            nn.Linear(hidden_features, out_features),
        )
        self.pos_net = nn.Sequential(
            nn.Linear(hidden_features, hidden_features),
            nn.Dropout(dropout),
            act(),
            nn.Linear(hidden_features, 1),
        )
        self.node_norm = (
            torch_geometric.nn.norm.LayerNorm(node_features)
            if norm_feats
            else nn.Identity()
        )
        self.coors_norm = (
            CoorsNorm(scale_init=norm_coors_scale_init)
            if norm_coords
            else nn.Identity()
        )
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight, gain=self.initialization_gain)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        x: Union[Tensor, OptPairTensor],
        pos: Union[Tensor, OptPairTensor],
        edge_index: Adj,
        edge_weight: OptTensor = None,
        edge_emb: OptTensor = None,
    ):
        if self.residual:
            residual = x if isinstance(x, Tensor) else x[1]
        x_dest, pos = self.propagate(
            edge_index, x=x, pos=pos, edge_weight=edge_weight, edge_emb=edge_emb,
        )
        if self.residual:
            x_dest = x_dest + residual
        return (x_dest, pos) if self.return_pos else x_dest

    def message(self, x_i, x_j, pos_i, pos_j, edge_weight=None, edge_emb=None):
        pos_dir = pos_i - pos_j
        dist = torch.norm(pos_dir, dim=-1, keepdim=True)
        rbf_feat = self.rbf(dist.squeeze(-1))

        parts = [self.node_norm(x_i), self.node_norm(x_j), rbf_feat]
        if edge_emb is not None:
            parts.append(edge_emb)
        inp = torch.cat(parts, dim=-1)

        node_message = self.message_net(inp)
        pos_message = self.coors_norm(pos_dir) * self.pos_net(node_message)

        if edge_weight is not None:
            node_message = node_message * edge_weight.unsqueeze(-1)
            pos_message = pos_message * edge_weight.unsqueeze(-1)

        return node_message, pos_message

    def aggregate(
        self,
        inputs: Tuple[Tensor, Tensor],
        index: Tensor,
        ptr: Tensor = None,
        dim_size: int = None,
    ) -> Tensor:
        node_msg, pos_msg = inputs
        return (
            self.node_aggr(node_msg, index, ptr, dim_size),
            self.cord_aggr(pos_msg, index, ptr, dim_size),
        )

    def update(self, message, x, pos):
        node_msg, pos_msg = message
        x_, pos_ = (x, pos) if isinstance(x, Tensor) else (x[1], pos[1])
        x_new = self.update_net(torch.cat((x_, node_msg), dim=-1))
        pos_new = pos_ + pos_msg if self.update_coords else pos
        return x_new, pos_new
