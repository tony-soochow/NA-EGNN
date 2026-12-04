from typing import Dict, List

import torch
import torch.nn.functional as F
import torchmetrics
from einops._torch_specific import allow_ops_in_compiled_graph
from hydra.utils import instantiate
from torch import Tensor, nn
from torch_geometric.nn.pool import knn
from torchmetrics import AUROC, Accuracy, JaccardIndex

from src.modules.losses import ConfidenceLoss, DiceLoss
from src.modules.metrics import DCA, DCC
from src.utils.constants import RES_IDS
from src.utils.misc import calc_group_var, multi_predictions, refine_predictions
from src.wrappers.base import WrapperBase

allow_ops_in_compiled_graph()


def _mean_features_per_graph(x: Tensor, batch_idx: Tensor) -> Tensor:
    """Mean ``x`` over nodes that share the same graph id (``batch_idx``).

    Args:
        x: Node features ``[N, D]``.
        batch_idx: Long tensor ``[N]`` with graph indices in ``0 .. num_graphs-1``.

    Returns:
        Tensor of shape ``[num_graphs, D]``.
    """
    if x.numel() == 0:
        return x
    num_graphs = int(batch_idx.max().item()) + 1
    dim = x.size(-1)
    idx = batch_idx.long().view(-1, 1).expand(-1, dim)
    sums = x.new_zeros(num_graphs, dim)
    counts = x.new_zeros(num_graphs, 1)
    sums.scatter_add_(0, idx, x)
    counts.scatter_add_(
        0, batch_idx.long().view(-1, 1), x.new_ones(x.size(0), 1)
    )
    return sums / counts.clamp(min=1.0)


# ---------------------------------------------------------------------------
# Helpers for the new confidence/diversity options.  Defined at module level so
# they are easy to unit-test and so the loss class stays readable.
# ---------------------------------------------------------------------------

def _confidence_target_from_distance(
    dists: Tensor, mode: str, threshold: float, soft_temperature: float
) -> Tensor:
    """Compute a per-VN target for confidence under the chosen ``mode``.

    Args:
        dists: VN→nearest-GT distances in real Å, shape ``[N_vn]``, detached.
        mode: ``"bce_hit"`` → hard 0/1 (dist < threshold).
              ``"soft_sigmoid"`` → smooth 0..1 via ``sigmoid(-(d-T)/τ)``.
        threshold: hit threshold in Å (typically the DCC threshold = 4 Å).
        soft_temperature: soft-label sharpness (only used in soft_sigmoid mode).
    """
    if mode == "bce_hit":
        return (dists < threshold).float()
    if mode == "soft_sigmoid":
        return torch.sigmoid(-(dists - threshold) / max(soft_temperature, 1e-6))
    raise ValueError(f"unknown confidence target mode: {mode!r}")


def _diversity_repulsion_loss(
    pred_pos: Tensor,
    pred_conf_logits: Tensor,
    batch_idx: Tensor,
    tau: float,
) -> Tensor:
    """Penalise pairs of VNs that are *both* highly confident *and* close.

    For each protein b, define a soft-confidence-weighted RBF repulsion::

        L_b = Σ_{i≠j∈b} σ(c_i) σ(c_j) · exp(-||q_i − q_j||² / (2τ²))

    Final loss is the mean of L_b over proteins, normalised by the number of
    off-diagonal pairs (so the magnitude is roughly comparable across batch
    sizes).

    Args:
        pred_pos: predicted VN coordinates, shape ``[N_vn, 3]`` (real Å).
        pred_conf_logits: raw confidence logits, shape ``[N_vn, 1]`` or
                          ``[N_vn]``.
        batch_idx: per-VN protein index, shape ``[N_vn]``.
        tau: repulsion length-scale in Å.  Recommended ≈ pocket size (4–6 Å).
    """
    if pred_conf_logits.dim() > 1:
        pred_conf_logits = pred_conf_logits.squeeze(-1)
    conf_prob = torch.sigmoid(pred_conf_logits)

    same_batch = batch_idx[:, None] == batch_idx[None, :]
    eye = torch.eye(
        pred_pos.shape[0], dtype=torch.bool, device=pred_pos.device
    )
    pair_mask = same_batch & ~eye  # [N, N] off-diagonal within-protein

    if not pair_mask.any():
        return pred_pos.new_zeros(())

    dist_sq = ((pred_pos[:, None] - pred_pos[None, :]) ** 2).sum(dim=-1)
    kernel = torch.exp(-dist_sq / (2.0 * tau * tau))
    pair_conf = conf_prob[:, None] * conf_prob[None, :]
    weighted = pair_conf * kernel * pair_mask.float()
    n_pairs = pair_mask.float().sum().clamp(min=1.0)
    return weighted.sum() / n_pairs


class BindingSitesLoss(nn.Module):
    """Composite loss for NA-EGNN binding-site models.

    Backward-compatible: with default arguments, behaviour is byte-equivalent
    to the original implementation.  New optional knobs:

    * ``confidence_target_mode``  – swap the original distance-regression
      target for a calibrated hit-probability target.
        - ``"default"`` (default): use ``confidence_loss`` (original
          ConfidenceLoss / piecewise distance target).
        - ``"bce_hit"``: BCE-with-logits against ``(dist < threshold)``.
          Best paired with NMS evaluation but trains slowly at first.
        - ``"soft_sigmoid"``: BCE against ``sigmoid(-(d-T)/τ)`` — smoother
          gradients near the threshold than ``bce_hit``; recommended starting
          point for calibration experiments.
    * ``confidence_hit_threshold`` – Å threshold for ``bce_hit`` /
      ``soft_sigmoid``.  Default 4.0 (matches DCC eval threshold).
    * ``confidence_soft_temperature`` – sharpness for ``soft_sigmoid``
      target (smaller → harder transition near the threshold).
    * ``diversity_weight`` – weight for VN repulsion regulariser
      (see :func:`_diversity_repulsion_loss`).  Default 0.0 (disabled).
    * ``diversity_tau`` – Å length-scale for the repulsion kernel.
    """

    def __init__(
        self,
        segmentation_loss: nn.Module = DiceLoss(),
        global_node_pos_loss: nn.Module = nn.HuberLoss(),
        confidence_loss: nn.Module = ConfidenceLoss(),
        segmentation_loss_weight: float = 1.0,
        global_node_pos_loss_weight: float = 1.0,
        confidence_loss_weight: float = 1.0,
        # ----- New optional knobs (defaults preserve old behaviour) -----
        confidence_target_mode: str = "default",
        confidence_hit_threshold: float = 4.0,
        confidence_soft_temperature: float = 1.0,
        diversity_weight: float = 0.0,
        diversity_tau: float = 6.0,
    ):
        super().__init__()
        if confidence_target_mode not in {"default", "bce_hit", "soft_sigmoid"}:
            raise ValueError(
                "confidence_target_mode must be one of "
                "'default', 'bce_hit', 'soft_sigmoid'; got "
                f"{confidence_target_mode!r}"
            )

        self.segmentation_loss = segmentation_loss
        self.global_node_pos_loss = global_node_pos_loss
        self.confidence_loss = confidence_loss
        self.segmentation_loss_weight = segmentation_loss_weight
        self.global_node_pos_loss_weight = global_node_pos_loss_weight
        self.confidence_loss_weight = confidence_loss_weight

        self.confidence_target_mode = str(confidence_target_mode)
        self.confidence_hit_threshold = float(confidence_hit_threshold)
        self.confidence_soft_temperature = float(confidence_soft_temperature)
        self.diversity_weight = float(diversity_weight)
        self.diversity_tau = float(diversity_tau)

    def forward(self, model, batch):
        pred_seg, pred_pos_global_node, _, preds_confidence = model(batch)

        seg_loss = self.segmentation_loss(pred_seg.squeeze(), batch["atom"].y)

        has_virtual_nodes = pred_pos_global_node.numel() > 0
        if not has_virtual_nodes:
            loss_dict = {
                "dist": pred_seg.new_zeros(()),
                "pos_loss": pred_seg.new_zeros(()),
                "pos_var": pred_seg.new_zeros(()),
                "seg_loss": seg_loss,
                "confidence_loss": pred_seg.new_zeros(()),
                "confidence_var": pred_seg.new_zeros(()),
                "loss": seg_loss * self.segmentation_loss_weight,
            }
            return loss_dict, (pred_seg, pred_pos_global_node, preds_confidence)

        x = pred_pos_global_node
        y = batch["atom"].bindingsite_center
        x_batch = batch["global_node"].batch
        y_batch = batch["atom"]["bindingsite_center_batch"]

        assign_index = knn(
            x=x,
            y=y,
            batch_x=x_batch,
            batch_y=y_batch,
            k=1,
        )

        dists = torch.norm(y[assign_index[0]] - x[assign_index[1]], dim=-1)
        global_node_pos_loss = self.global_node_pos_loss(
            y[assign_index[0]], x[assign_index[1]]
        )
        pos_var = calc_group_var(x, x_batch).mean()
        conf_var = calc_group_var(preds_confidence, x_batch).mean()

        confidence_assign_index = knn(
            x=y,
            y=x,
            batch_x=y_batch,
            batch_y=x_batch,
            k=1,
        )
        dists_confidence = torch.norm(
            y[confidence_assign_index[1]] - x[confidence_assign_index[0]], dim=-1
        ).detach()

        # ----- Confidence loss: original mode keeps byte-equivalence. -----
        if self.confidence_target_mode == "default":
            confidence_loss = self.confidence_loss(
                dists_confidence, preds_confidence.squeeze()
            )
        else:
            target = _confidence_target_from_distance(
                dists_confidence,
                mode=self.confidence_target_mode,
                threshold=self.confidence_hit_threshold,
                soft_temperature=self.confidence_soft_temperature,
            )
            confidence_loss = F.binary_cross_entropy_with_logits(
                preds_confidence.squeeze(), target
            )

        total = (
            global_node_pos_loss * self.global_node_pos_loss_weight
            + seg_loss * self.segmentation_loss_weight
            + confidence_loss * self.confidence_loss_weight
        )

        # ----- Optional diversity regulariser (default OFF). -----
        loss_dict_extras: Dict[str, Tensor] = {}
        if self.diversity_weight > 0:
            div_loss = _diversity_repulsion_loss(
                pred_pos=x,
                pred_conf_logits=preds_confidence,
                batch_idx=x_batch,
                tau=self.diversity_tau,
            )
            total = total + self.diversity_weight * div_loss
            loss_dict_extras["diversity_loss"] = div_loss

        loss_dict = {
            "dist": dists.mean(),
            "pos_loss": global_node_pos_loss,
            "pos_var": pos_var,
            "seg_loss": seg_loss,
            "confidence_loss": confidence_loss,
            "confidence_var": conf_var,
            **loss_dict_extras,
            "loss": total,
        }

        return loss_dict, (pred_seg, pred_pos_global_node, preds_confidence)


class BindingSitesWrapper(WrapperBase):
    """Wrapper that coordinates model, sampling, and training."""

    backbone: nn.Module

    def __init__(
        self,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.backbone = instantiate(self.hparams.backbone)
        self.backbone = torch.compile(
            self.backbone,
            disable=not self.hparams.compile,
            fullgraph=True,
            dynamic=True,
        )

        self.loss = instantiate(self.hparams.loss)
        metrics = torchmetrics.MetricCollection(
            {
                "acc": Accuracy(task="binary"),
                "auroc": AUROC(task="binary"),
                "iou": JaccardIndex(task="binary"),
            }
        )
        self.train_seg_metrics = metrics.clone(prefix="train/")
        self.val_seg_metrics = metrics.clone(prefix="val/")

        threshold = self.hparams.threshold
        self.val_dcc = DCC(threshold=threshold)
        self.val_dca = DCA(threshold=threshold)
        self.val_dcc_ranked = DCC(threshold=threshold)
        self.val_dca_ranked = DCA(threshold=threshold)
        self.val_dcc_rand_ranked = DCC(threshold=threshold)
        self.val_dca_rand_ranked = DCA(threshold=threshold)

    def forward(self, batch: Dict[str, Tensor]) -> Tensor:
        x_atom = batch.x_dict["atom"]
        pos_atom = batch.pos_dict["atom"] / self.hparams.scaling_factor
        x_global_node = batch.x_dict["global_node"]
        pos_global_node = batch.pos_dict["global_node"] / self.hparams.scaling_factor

        if not getattr(self.hparams, "use_esm_embeddings", True):
            n_oh = len(RES_IDS)
            oh_atom = x_atom[:, :n_oh]
            mean_per_g = _mean_features_per_graph(oh_atom, batch["atom"].batch)
            x_atom = oh_atom
            x_global_node = mean_per_g[batch["global_node"].batch.long()]

        # Append residue burial depth to atom features if available.
        # res_depths is stored in the graph but excluded from x by the dataset
        # pipeline.  Normalise to roughly [0, 1] by dividing by a fixed scale.
        if getattr(self.hparams, "use_res_depths", False):
            res_depths = batch["atom"].res_depths.float()   # [N, 1]
            if res_depths.dim() == 1:
                res_depths = res_depths.unsqueeze(-1)
            res_depths_norm = res_depths / 8.0              # typical max ~8 Å
            x_atom = torch.cat([x_atom, res_depths_norm], dim=-1)
            # Global nodes have no inherent depth — pad with zeros so the
            # shared input_mapping receives the same dimensionality.
            x_global_node = torch.cat(
                [
                    x_global_node,
                    torch.zeros(
                        x_global_node.shape[0], 1, device=x_global_node.device
                    ),
                ],
                dim=-1,
            )
        edge_index_atom_atom = batch.edge_index_dict[("atom", "to", "atom")]
        edge_index_atom_global_node = batch.edge_index_dict[
            ("atom", "to", "global_node")
        ]
        edge_index_global_node_atom = batch.edge_index_dict[
            ("global_node", "to", "atom")
        ]

        x_atom, pos_global_node, x_global_node, confidence_out = self.backbone(
            x_atom,
            pos_atom,
            x_global_node,
            pos_global_node,
            edge_index_atom_atom,
            edge_index_atom_global_node,
            edge_index_global_node_atom,
        )

        pos_global_node = pos_global_node * self.hparams.scaling_factor
        return x_atom, pos_global_node, x_global_node, confidence_out

    def model_step(self, batch: Dict[str, Tensor]) -> tuple[Dict[str, Tensor], Tensor]:
        loss_dict, preds = self.loss(model=self, batch=batch)
        return loss_dict, preds

    def training_step(self, batch: Dict[str, Tensor]) -> Tensor:
        loss, _ = self.model_step(batch)
        self.log_dict(
            {f"train/{k}": v for k, v in loss.items()},
            prog_bar=True,
            sync_dist=True,
            batch_size=batch["global_node"].batch.unique().numel(),
        )
        return loss

    def validation_step(self, batch: Dict[str, Tensor]) -> Tensor:
        loss, preds = self.model_step(batch)
        self.log_dict(
            {f"val/{k}": v for k, v in loss.items()},
            prog_bar=True,
            sync_dist=True,
            batch_size=batch["global_node"].batch.unique().numel(),
        )

        pred_seg, pred_pos_global_node, preds_confidence = preds

        self.val_seg_metrics(pred_seg.squeeze(), batch["atom"].y)
        self.log_dict(self.val_seg_metrics, on_step=False, on_epoch=True)

        if pred_pos_global_node.numel() == 0:
            return loss

        preds_pos_global_node = pred_pos_global_node
        batch_global_nodes = batch["global_node"].batch

        binding_site_center = batch["atom"].bindingsite_center
        self.val_dcc(
            coords_global_nodes=preds_pos_global_node,
            coords_bindingsites=binding_site_center,
            batch_global_nodes=batch_global_nodes,
            batch_bindingsites=batch["atom"]["bindingsite_center_batch"],
        )
        self.val_dca(
            coords_global_nodes=preds_pos_global_node,
            coords_ligands=batch["ligand"].ligand_coords,
            ligand_ids=batch["ligand"].ligand_ids,
            batch_global_nodes=batch_global_nodes,
            batch_ligands=batch["ligand"].ligand_coords_batch,
        )

        self.val_dcc_ranked(
            coords_global_nodes=preds_pos_global_node,
            coords_bindingsites=binding_site_center,
            batch_global_nodes=batch_global_nodes,
            batch_bindingsites=batch["atom"]["bindingsite_center_batch"],
            global_node_confidence=preds_confidence,
        )

        self.val_dca_ranked(
            coords_global_nodes=preds_pos_global_node,
            coords_ligands=batch["ligand"].ligand_coords,
            ligand_ids=batch["ligand"].ligand_ids,
            batch_global_nodes=batch_global_nodes,
            batch_ligands=batch["ligand"].ligand_coords_batch,
            global_node_confidence=preds_confidence,
        )
        rand_confs = torch.rand_like(preds_confidence)
        self.val_dcc_rand_ranked(
            coords_global_nodes=preds_pos_global_node,
            coords_bindingsites=binding_site_center,
            batch_global_nodes=batch_global_nodes,
            batch_bindingsites=batch["atom"]["bindingsite_center_batch"],
            global_node_confidence=rand_confs,
        )
        self.val_dca_rand_ranked(
            coords_global_nodes=preds_pos_global_node,
            coords_ligands=batch["ligand"].ligand_coords,
            ligand_ids=batch["ligand"].ligand_ids,
            batch_global_nodes=batch_global_nodes,
            batch_ligands=batch["ligand"].ligand_coords_batch,
            global_node_confidence=rand_confs,
        )

        self.log(
            "val/dcc",
            self.val_dcc,
            on_step=False,
            on_epoch=True,
        )
        self.log(
            "val/dca",
            self.val_dca,
            on_step=False,
            on_epoch=True,
        )
        self.log(
            "val/dcc_ranked",
            self.val_dcc_ranked,
            on_step=False,
            on_epoch=True,
        )
        self.log(
            "val/dca_ranked",
            self.val_dca_ranked,
            on_step=False,
            on_epoch=True,
        )
        self.log(
            "val/dcc_rand_ranked",
            self.val_dcc_rand_ranked,
            on_step=False,
            on_epoch=True,
        )
        self.log(
            "val/dca_rand_ranked",
            self.val_dca_rand_ranked,
            on_step=False,
            on_epoch=True,
        )

    def predict_step(
        self, batch: Dict[str, Tensor], batch_idx: int, dataloader_idx: int = 0
    ) -> List[Dict[str, Tensor]]:
        (
            pred_pos,
            pred_conf,
            batch_global_nodes,
            init_pos,
        ) = multi_predictions(
            model=self,
            batch=batch,
            num_cycles=self.hparams.pred_cycles,
        )

        # Optional test-time refinement (Plan A).  Default off → byte-wise
        # equivalent to the pre-refinement code path.
        # Activate with:
        #   model.refine_cycles=2 model.refine_radius=8.0
        refine_cycles = int(getattr(self.hparams, "refine_cycles", 0) or 0)
        refine_radius = float(getattr(self.hparams, "refine_radius", 0.0) or 0.0)

        if refine_cycles > 0 and refine_radius > 0:
            # Use the very last cycle's VN positions as the starting point.
            # Each cycle contributed N_vn_total positions; the last cycle is
            # the trailing slice.
            n_per_cycle = int(batch["global_node"].batch.shape[0])
            last_vn_pos = pred_pos[-n_per_cycle:]

            refined_pos, refined_conf, refined_batch = refine_predictions(
                model=self,
                batch=batch,
                final_vn_pos=last_vn_pos,
                refine_cycles=refine_cycles,
                refine_radius=refine_radius,
            )

            if refined_pos.shape[0] > 0:
                pred_pos = torch.cat([pred_pos, refined_pos], dim=0)
                pred_conf = torch.cat([pred_conf, refined_conf], dim=0)
                batch_global_nodes = torch.cat(
                    [batch_global_nodes, refined_batch], dim=0
                )

        coords_global_nodes = pred_pos
        protein_names = batch["protein_name"]

        batch_outputs: List[Dict[str, Tensor]] = []
        for batch_global_node, i in enumerate(batch_global_nodes.unique()):
            s_coords = coords_global_nodes[batch_global_node == batch_global_nodes]
            s_confs = pred_conf[batch_global_node == batch_global_nodes]

            output_dict = {
                "protein_name": [protein_names[i]] * s_coords.shape[0],
                "coords": s_coords,
                "confidence": s_confs,
            }

            if self.hparams.save_vn_initial_pos:
                # Refined points have no recorded initial position; pad with
                # NaN so per-row alignment with the returned coords is kept.
                n_init = init_pos.shape[0]
                n_extra = s_coords.shape[0] - (
                    init_pos[batch_global_node == batch_global_nodes].shape[0]
                    if n_init > 0
                    else 0
                )
                init_for_batch = init_pos[
                    batch_global_node == batch_global_nodes[: n_init]
                ] if n_init > 0 else torch.empty((0, 3))
                if n_extra > 0:
                    pad = torch.full(
                        (n_extra, 3), float("nan"), dtype=init_for_batch.dtype
                    )
                    init_for_batch = torch.cat([init_for_batch, pad], dim=0)
                output_dict["vn_initial_pos"] = init_for_batch
            batch_outputs.append(output_dict)

        return batch_outputs
