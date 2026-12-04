"""NA-EGNN: neighborhood-adaptive E(3)-equivariant GNN with virtual nodes.

Protein ligand-binding site prediction with three-stage equivariant message
passing (atom→atom, atom→virtual-node, virtual-node→atom) and
neighborhood-adaptive attention (NaAtt).
"""

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.nn import Aggregation, MeanAggregation, MessagePassing, SumAggregation

from src.utils.checkpoint_compat import normalize_attention_type

from .attention import EdgeConditionedAttention, NeighborhoodAdaptiveAttention
from .layers import EGNNLayer, EnhancedEGNNLayer
from .utils import ExpNormalSmearing


def _resolve_atom_atom_attention_mode(
    atom_atom_attention_type: str, use_aa_attention: bool
) -> str:
    """Resolve atom→atom weighting: explicit type overrides legacy ``use_aa_attention``."""
    atom_atom_attention_type = normalize_attention_type(atom_atom_attention_type)
    if atom_atom_attention_type not in {"none", "edge", "naatt"}:
        raise ValueError(
            "atom_atom_attention_type must be 'none', 'edge', or 'naatt'; "
            f"got {atom_atom_attention_type!r}"
        )
    if atom_atom_attention_type != "none":
        return atom_atom_attention_type
    if use_aa_attention:
        return "edge"
    return "none"


class NodeInit(MessagePassing):
    """One-round RBF-weighted aggregation to warm up node features.

    Each residue aggregates distance-weighted neighbour signals before the
    main loop, giving the model an immediate sense of local structural context.
    """

    def __init__(self, node_dim: int, n_rbf: int = 32, cutoff: float = 5.0):
        super().__init__(aggr="add")
        self.rbf = ExpNormalSmearing(cutoff=cutoff, n_rbf=n_rbf)
        self.W_msg = nn.Linear(n_rbf, node_dim)
        self.W_update = nn.Sequential(
            nn.Linear(2 * node_dim, node_dim),
            nn.SiLU(),
            nn.Linear(node_dim, node_dim),
        )
        self.ln = nn.LayerNorm(node_dim)

    def forward(self, h: Tensor, pos: Tensor, edge_index: Tensor) -> Tensor:
        src, dst = edge_index
        mask = src != dst
        edge_index_clean = edge_index[:, mask]
        src_c = edge_index_clean[0]
        dst_c = edge_index_clean[1]

        dist = (pos[src_c] - pos[dst_c]).norm(dim=-1)
        rbf = self.rbf(dist)

        m = self.propagate(edge_index_clean, h=h, rbf=rbf)
        return self.ln(self.W_update(torch.cat([h, m], dim=-1)))

    def message(self, h_j: Tensor, rbf: Tensor) -> Tensor:
        return h_j * self.W_msg(rbf)


class EdgeEmbeddingInit(nn.Module):
    """Initialize persistent edge embeddings from endpoint features × RBF."""

    def __init__(
        self, node_dim: int, edge_dim: int, n_rbf: int = 32, cutoff: float = 5.0
    ):
        super().__init__()
        self.rbf = ExpNormalSmearing(cutoff=cutoff, n_rbf=n_rbf)
        self.W_rbf = nn.Linear(n_rbf, edge_dim)
        self.proj = nn.Linear(node_dim, edge_dim)
        self.ln = nn.LayerNorm(edge_dim)

    def forward(self, x: Tensor, pos: Tensor, edge_index: Tensor) -> Tensor:
        src, dst = edge_index
        dist = (pos[src] - pos[dst]).norm(dim=-1)
        rbf = self.rbf(dist)
        return self.ln((self.proj(x[src]) + self.proj(x[dst])) * self.W_rbf(rbf))


class EdgeUpdate(nn.Module):
    """Residual MLP that updates edge embeddings each layer."""

    def __init__(self, node_dim: int, edge_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(node_dim + edge_dim, edge_dim),
            nn.SiLU(),
            nn.Linear(edge_dim, edge_dim),
        )

    def forward(self, edge_emb: Tensor, x: Tensor, edge_index: Tensor) -> Tensor:
        src, dst = edge_index
        context = x[src] + x[dst]
        return edge_emb + self.mlp(torch.cat([context, edge_emb], dim=-1))


class NAEGNN(nn.Module):
    """NA-EGNN backbone: three-stage equivariant message passing with NaAtt.

    Parameters
    ----------
    input_features : int
        Raw node feature dimension (e.g. 1301 for one-hot + ESM, or 1302 with
        res_depths).
    node_features, hidden_features, out_features : int
        Internal dimensions.
    edge_features : int
        Edge feature dim for scalar-distance layers (used when use_rbf=False).
    num_layers : int
        Number of message passing layers.
    act : nn.Module
        Activation function (partial).
    weight_share : bool
        Share parameters across all layers.

    use_rbf : bool
        Use RBF distance encoding for all message passing layers.
    n_rbf : int
        Number of radial basis functions.
    cutoff : float
        RBF cutoff radius (in scaled coordinate space).
    use_node_init : bool
        NodeInit pre-aggregation before main loop.
    use_edge_emb : bool
        Evolving edge embeddings for atom-atom (requires use_rbf=True).
    edge_dim : int
        Dimensionality of persistent edge embeddings.
    use_aa_attention : bool
        Legacy: if True and ``atom_atom_attention_type`` is ``none``, use edge attention.
    atom_atom_attention_type : {"none", "edge", "naatt"}
        Atom→atom edge weights: ``none`` (mean aggregate), ``edge`` (GotenNet-style, needs
        ``use_rbf``), ``naatt`` (neighborhood-adaptive NaAtt, same module as R→V / V→R).

    num_naatt_heads : int
        NaAtt heads for atom → VN.
    atom_vn_attention_type : {"none", "naatt"}
        Attention for atom → VN direction.
    reverse_attention_type : {"naatt", "none"}
        Attention for VN → atom direction.
    """

    def __init__(
        self,
        input_features: int,
        node_features: int,
        edge_features: int = 1,
        hidden_features: int = 100,
        out_features: int = 100,
        num_layers: int = 5,
        act: nn.Module = nn.SiLU,
        dropout: float = 0.1,
        node_aggr: Aggregation = MeanAggregation,
        cord_aggr: Aggregation = MeanAggregation,
        update_coords: bool = True,
        residual: bool = True,
        norm_coords: bool = True,
        norm_coors_scale_init: float = 1e-2,
        norm_feats: bool = True,
        initialization_gain: float = 1,
        weight_share: bool = False,
        # --- RBF and GotenNet-inspired ---
        use_rbf: bool = True,
        n_rbf: int = 32,
        cutoff: float = 5.0,
        use_node_init: bool = True,
        use_edge_emb: bool = False,
        edge_dim: int = 50,
        use_aa_attention: bool = False,
        atom_atom_attention_type: str = "none",
        num_attn_heads: int = 4,
        attn_dropout: float = 0.0,
        num_aa_naatt_heads: int = 4,
        aa_naatt_feat_temperature_init: float = 1.0,
        aa_naatt_spatial_temperature_init: float = 10.0,
        aa_naatt_dropout: float = 0.0,
        # --- NaAtt (atom → VN) ---
        atom_vn_attention_type: str = "naatt",
        num_naatt_heads: int = 4,
        naatt_feat_temperature_init: float = 1.0,
        naatt_spatial_temperature_init: float = 1.0,
        naatt_dropout: float = 0.0,
        naatt_use_feature_proj: bool = True,
        # --- Reverse attention (VN → atom) ---
        reverse_attention_type: str = "naatt",
        num_reverse_naatt_heads: int = 4,
        reverse_naatt_feat_temperature_init: float = 1.0,
        reverse_naatt_spatial_temperature_init: float = 1.0,
        reverse_naatt_dropout: float = 0.0,
    ):
        super().__init__()
        atom_atom_attention_type = normalize_attention_type(atom_atom_attention_type)
        atom_vn_attention_type = normalize_attention_type(atom_vn_attention_type)
        reverse_attention_type = normalize_attention_type(reverse_attention_type)

        if atom_vn_attention_type not in {"none", "naatt"}:
            raise ValueError(
                f"atom_vn_attention_type must be 'none' or 'naatt'; "
                f"got {atom_vn_attention_type!r}"
            )
        if reverse_attention_type not in {"naatt", "none"}:
            raise ValueError(
                f"reverse_attention_type must be 'naatt' or 'none'; "
                f"got {reverse_attention_type!r}"
            )
        if use_edge_emb and not use_rbf:
            raise ValueError("use_edge_emb requires use_rbf=True")

        aa_attn_mode = _resolve_atom_atom_attention_mode(
            atom_atom_attention_type, use_aa_attention
        )
        if aa_attn_mode == "edge" and not use_rbf:
            raise ValueError(
                "atom_atom_attention_type='edge' (or legacy use_aa_attention=True) "
                "requires use_rbf=True"
            )

        self.num_layers = num_layers
        self.weight_share = weight_share
        self.use_rbf = use_rbf
        self.use_node_init = use_node_init
        self.use_edge_emb = use_edge_emb
        self.use_aa_attention = use_aa_attention
        self.atom_atom_attention_type = atom_atom_attention_type
        self.aa_attn_mode = aa_attn_mode
        self.atom_vn_attention_type = atom_vn_attention_type
        self.reverse_attention_type = reverse_attention_type
        self.node_aggr = node_aggr
        self.cord_aggr = cord_aggr

        eff_edge_dim = edge_dim if use_edge_emb else 0

        # --- Input mapping ---
        self.input_mapping = nn.Linear(input_features, node_features)

        # --- Optional NodeInit ---
        if use_node_init:
            self.node_init = NodeInit(node_features, n_rbf=n_rbf, cutoff=cutoff)

        # --- Optional edge embedding init ---
        if use_edge_emb:
            self.edge_emb_init = EdgeEmbeddingInit(
                node_features, edge_dim, n_rbf=n_rbf, cutoff=cutoff
            )

        # --- Attention module kwargs ---
        naatt_kwargs = dict(
            feature_dim=node_features,
            num_heads=num_naatt_heads,
            feat_temperature_init=naatt_feat_temperature_init,
            spatial_temperature_init=naatt_spatial_temperature_init,
            dropout=naatt_dropout,
            use_feature_proj=naatt_use_feature_proj,
        )
        reverse_naatt_kwargs = dict(
            feature_dim=node_features,
            num_heads=num_reverse_naatt_heads,
            feat_temperature_init=reverse_naatt_feat_temperature_init,
            spatial_temperature_init=reverse_naatt_spatial_temperature_init,
            dropout=reverse_naatt_dropout,
            use_feature_proj=naatt_use_feature_proj,
        )
        aa_attn_kwargs = dict(
            node_dim=node_features,
            edge_dim=eff_edge_dim,
            n_rbf=n_rbf,
            cutoff=cutoff,
            num_heads=num_attn_heads,
            dropout=attn_dropout,
        )
        aa_naatt_kwargs = dict(
            feature_dim=node_features,
            num_heads=num_aa_naatt_heads,
            feat_temperature_init=aa_naatt_feat_temperature_init,
            spatial_temperature_init=aa_naatt_spatial_temperature_init,
            dropout=aa_naatt_dropout,
            use_feature_proj=naatt_use_feature_proj,
        )

        def _build_reverse():
            if reverse_attention_type == "naatt":
                return NeighborhoodAdaptiveAttention(**reverse_naatt_kwargs)
            return nn.Identity()

        av_uses_attention = atom_vn_attention_type == "naatt"
        # --- Layer construction kwargs ---
        layer_kwargs = dict(
            node_features=node_features,
            edge_features=edge_features,
            hidden_features=hidden_features,
            out_features=out_features,
            act=act,
            dropout=dropout,
            node_aggr=node_aggr,
            cord_aggr=cord_aggr,
            update_coords=update_coords,
            residual=residual,
            norm_coords=norm_coords,
            norm_coors_scale_init=norm_coors_scale_init,
            norm_feats=norm_feats,
            initialization_gain=initialization_gain,
            use_rbf=use_rbf,
            n_rbf=n_rbf,
            cutoff=cutoff,
            eff_edge_dim=eff_edge_dim,
            use_aa_attention=(aa_attn_mode in ("edge", "naatt")),
            av_uses_attention=av_uses_attention,
            reverse_uses_attention=(reverse_attention_type != "none"),
        )

        if weight_share:
            self.shared_layer = self._create_layer(**layer_kwargs)
            if av_uses_attention:
                self.shared_naatt = NeighborhoodAdaptiveAttention(**naatt_kwargs)
            self.shared_reverse = _build_reverse()
            if aa_attn_mode == "edge":
                self.shared_aa_attn = EdgeConditionedAttention(**aa_attn_kwargs)
            if aa_attn_mode == "naatt":
                self.shared_aa_naatt = NeighborhoodAdaptiveAttention(**aa_naatt_kwargs)
            if use_edge_emb:
                self.shared_edge_update = EdgeUpdate(node_features, edge_dim)
        else:
            self.layers = nn.ModuleList(
                [self._create_layer(**layer_kwargs) for _ in range(num_layers)]
            )
            if av_uses_attention:
                self.naatt_modules = nn.ModuleList(
                    [NeighborhoodAdaptiveAttention(**naatt_kwargs) for _ in range(num_layers)]
                )
            self.reverse_modules = nn.ModuleList(
                [_build_reverse() for _ in range(num_layers)]
            )
            if aa_attn_mode == "edge":
                self.aa_attn_modules = nn.ModuleList(
                    [EdgeConditionedAttention(**aa_attn_kwargs) for _ in range(num_layers)]
                )
            if aa_attn_mode == "naatt":
                self.aa_naatt_modules = nn.ModuleList(
                    [NeighborhoodAdaptiveAttention(**aa_naatt_kwargs) for _ in range(num_layers)]
                )
            if use_edge_emb:
                self.edge_update_modules = nn.ModuleList(
                    [EdgeUpdate(node_features, edge_dim) for _ in range(num_layers)]
                )

        # --- Output heads ---
        self.head = nn.Sequential(
            nn.Linear(out_features, out_features),
            nn.Dropout(dropout),
            act(),
            nn.Linear(out_features, 1),
        )
        self.confidence_mlp = nn.Sequential(
            nn.Linear(out_features, out_features),
            nn.Dropout(dropout),
            act(),
            nn.Linear(out_features, 1),
        )

    @staticmethod
    def _create_layer(
        node_features,
        edge_features,
        hidden_features,
        out_features,
        act,
        dropout,
        node_aggr,
        cord_aggr,
        update_coords,
        residual,
        norm_coords,
        norm_coors_scale_init,
        norm_feats,
        initialization_gain,
        use_rbf,
        n_rbf,
        cutoff,
        eff_edge_dim,
        use_aa_attention,
        av_uses_attention,
        reverse_uses_attention,
    ):
        """Build one three-part message-passing block."""
        reverse_aggr = SumAggregation if reverse_uses_attention else node_aggr
        reverse_cord_aggr = SumAggregation if reverse_uses_attention else cord_aggr
        av_aggr = SumAggregation if av_uses_attention else node_aggr
        av_cord_aggr = SumAggregation if av_uses_attention else cord_aggr

        if use_aa_attention:
            aa_node_aggr, aa_cord_aggr = SumAggregation, SumAggregation
        else:
            aa_node_aggr, aa_cord_aggr = node_aggr, cord_aggr

        if use_rbf:
            common_rbf = dict(
                node_features=node_features,
                hidden_features=hidden_features,
                out_features=out_features,
                act=act,
                n_rbf=n_rbf,
                cutoff=cutoff,
                dropout=dropout,
                residual=residual,
                update_coords=update_coords,
                norm_coords=norm_coords,
                norm_coors_scale_init=norm_coors_scale_init,
                norm_feats=norm_feats,
                initialization_gain=initialization_gain,
            )
            return nn.ModuleDict(
                {
                    "atom_to_atom": EnhancedEGNNLayer(
                        **common_rbf,
                        edge_dim=eff_edge_dim,
                        node_aggr=aa_node_aggr,
                        cord_aggr=aa_cord_aggr,
                    ),
                    "atom_to_global_node": EnhancedEGNNLayer(
                        **common_rbf,
                        edge_dim=0,
                        node_aggr=av_aggr,
                        cord_aggr=av_cord_aggr,
                    ),
                    "global_node_to_atom": EnhancedEGNNLayer(
                        **common_rbf,
                        edge_dim=0,
                        node_aggr=reverse_aggr,
                        cord_aggr=reverse_cord_aggr,
                    ),
                }
            )
        else:
            common = dict(
                node_features=node_features,
                edge_features=edge_features,
                hidden_features=hidden_features,
                out_features=out_features,
                act=act,
                dropout=dropout,
                residual=residual,
                update_coords=update_coords,
                norm_coords=norm_coords,
                norm_coors_scale_init=norm_coors_scale_init,
                norm_feats=norm_feats,
                initialization_gain=initialization_gain,
            )
            return nn.ModuleDict(
                {
                    "atom_to_atom": EGNNLayer(
                        **common,
                        node_aggr=aa_node_aggr,
                        cord_aggr=aa_cord_aggr,
                    ),
                    "atom_to_global_node": EGNNLayer(
                        **common,
                        node_aggr=av_aggr,
                        cord_aggr=av_cord_aggr,
                    ),
                    "global_node_to_atom": EGNNLayer(
                        **common,
                        node_aggr=reverse_aggr,
                        cord_aggr=reverse_cord_aggr,
                    ),
                }
            )

    def forward(
        self,
        x_atom: Tensor,
        pos_atom: Tensor,
        x_global_node: Tensor,
        pos_global_node: Tensor,
        edge_index_atom_atom: Tensor,
        edge_index_atom_global_node: Tensor,
        edge_index_global_node_atom: Tensor,
    ):
        x_atom = self.input_mapping(x_atom)
        x_global_node = self.input_mapping(x_global_node)

        # --- Optional NodeInit warm-up ---
        if self.use_node_init:
            x_atom = self.node_init(x_atom, pos_atom, edge_index_atom_atom)

        # --- Optional edge embedding init ---
        e_aa: Optional[Tensor] = None
        if self.use_edge_emb:
            e_aa = self.edge_emb_init(x_atom, pos_atom, edge_index_atom_atom)

        has_virtual_nodes = x_global_node.shape[0] > 0

        # --- Main loop ---
        for i in range(self.num_layers):
            layer = self.shared_layer if self.weight_share else self.layers[i]
            reverse_attn = (
                self.shared_reverse
                if self.weight_share
                else self.reverse_modules[i]
            )

            # 1) atom → atom
            aa_weight: Optional[Tensor] = None
            if self.aa_attn_mode == "naatt":
                aa_naatt = (
                    self.shared_aa_naatt
                    if self.weight_share
                    else self.aa_naatt_modules[i]
                )
                aa_weight = aa_naatt(
                    x_source=x_atom,
                    pos_source=pos_atom,
                    pos_target=pos_atom,
                    edge_index=edge_index_atom_atom,
                    num_target_nodes=x_atom.shape[0],
                )
            elif self.aa_attn_mode == "edge":
                aa_attn_mod = (
                    self.shared_aa_attn
                    if self.weight_share
                    else self.aa_attn_modules[i]
                )
                aa_weight = aa_attn_mod(
                    x_atom, pos_atom, edge_index_atom_atom, e_aa
                )

            if self.use_rbf:
                x_atom, pos_atom = layer["atom_to_atom"](
                    x=(x_atom, x_atom),
                    edge_index=edge_index_atom_atom,
                    pos=(pos_atom, pos_atom),
                    edge_weight=aa_weight,
                    edge_emb=e_aa,
                )
            else:
                x_atom, pos_atom = layer["atom_to_atom"](
                    x=(x_atom, x_atom),
                    edge_index=edge_index_atom_atom,
                    pos=(pos_atom, pos_atom),
                    edge_weight=aa_weight,
                )

            # Update edge embeddings
            if self.use_edge_emb:
                edge_upd = (
                    self.shared_edge_update
                    if self.weight_share
                    else self.edge_update_modules[i]
                )
                e_aa = edge_upd(e_aa, x_atom, edge_index_atom_atom)

            if not has_virtual_nodes:
                continue

            # 2) atom → global_node (optional NaAtt)
            av_weights: Optional[Tensor] = None
            if self.atom_vn_attention_type == "naatt":
                av_naatt = (
                    self.shared_naatt
                    if self.weight_share
                    else self.naatt_modules[i]
                )
                av_weights = av_naatt(
                    x_source=x_atom,
                    pos_source=pos_atom,
                    pos_target=pos_global_node,
                    edge_index=edge_index_atom_global_node,
                    num_target_nodes=x_global_node.shape[0],
                )
            x_global_node, pos_global_node = layer["atom_to_global_node"](
                x=(x_atom, x_global_node),
                edge_index=edge_index_atom_global_node,
                pos=(pos_atom, pos_global_node),
                edge_weight=av_weights,
            )

            # 3) global_node → atom (optional reverse NaAtt)
            reverse_weights = None
            if self.reverse_attention_type == "naatt":
                reverse_weights = reverse_attn(
                    x_source=x_global_node,
                    pos_source=pos_global_node,
                    pos_target=pos_atom,
                    edge_index=edge_index_global_node_atom,
                    num_target_nodes=x_atom.shape[0],
                )
            x_atom, pos_atom = layer["global_node_to_atom"](
                x=(x_global_node, x_atom),
                edge_index=edge_index_global_node_atom,
                pos=(pos_global_node, pos_atom),
                edge_weight=reverse_weights,
            )

        # --- Output heads ---
        x_atom = self.head(x_atom)
        if has_virtual_nodes:
            confidence_out = self.confidence_mlp(x_global_node)
        else:
            confidence_out = x_atom.new_zeros(0, 1)

        return x_atom, pos_global_node, x_global_node, confidence_out
