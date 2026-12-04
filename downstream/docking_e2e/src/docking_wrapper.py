"""Lightning module: NA-EGNN backbone + trainable end-to-end docking head."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import hydra
import lightning as L
import rootutils
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf, open_dict
from torch import Tensor

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.wrappers.bindingsites import BindingSitesWrapper  # noqa: E402

from docking_loss import DockingLoss  # noqa: E402
from pose_refine import refine_coords_from_distance_map  # noqa: E402
from na_egnn_dock_head import NAEGNNDockHead  # noqa: E402


class NAEGNNDockingModule(L.LightningModule):
    """Fine-tune NA-EGNN with an end-to-end pose prediction head."""

    def __init__(
        self,
        pretrained_ckpt: str,
        lr: float = 1e-4,
        backbone_lr: float = 1e-5,
        freeze_backbone: bool = False,
        residue_dim: int = 100,
        vn_dim: int = 100,
        pose_weight: float = 1.0,
        dist_map_weight: float = 0.5,
        pocket_weight: float = 0.1,
        refine_steps: int = 0,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.refine_steps = refine_steps
        self.pocket_model = self._load_pretrained(pretrained_ckpt)
        self.dock_head = NAEGNNDockHead(residue_dim=residue_dim, vn_dim=vn_dim)
        self.loss_fn = DockingLoss(pose_weight, dist_map_weight, pocket_weight)
        self._atom_hidden: List[Tensor] = []
        self._hook = self.pocket_model.backbone.head.register_forward_hook(
            self._capture_atom_hidden
        )
        if freeze_backbone:
            for p in self.pocket_model.backbone.parameters():
                p.requires_grad = False

    @staticmethod
    def _sanitize_backbone(backbone: Any) -> Any:
        """Normalize backbone hparams from checkpoint (incl. NaAtt field names)."""
        bb = OmegaConf.to_container(backbone, resolve=True)
        if not isinstance(bb, dict):
            return backbone
        from src.utils.checkpoint_compat import sanitize_backbone_hparams

        if isinstance(bb, dict):
            sanitize_backbone_hparams(bb)
        return OmegaConf.create(bb)

    @staticmethod
    def _load_pretrained(ckpt_path: str) -> BindingSitesWrapper:
        repo_root = rootutils.find_root(search_from=__file__, indicator=".project-root")
        ckpt_path_str = str(ckpt_path)
        with hydra.initialize_config_dir(
            version_base="1.3",
            config_dir=str(repo_root / "configs"),
        ):
            cfg = hydra.compose(
                config_name="eval",
                overrides=[
                    "experiment=na_egnn",
                    "model=na_egnn",
                    f"ckpt_path={ckpt_path_str}",
                    "model.compile=false",
                    "model.pred_cycles=1",
                ],
            )
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        saved = payload.get("hyper_parameters") or {}
        saved_model = OmegaConf.create(saved)
        if "backbone" in saved_model:
            saved_bb = NAEGNNDockingModule._sanitize_backbone(saved_model.backbone)
            with open_dict(cfg.model):
                cfg.model.backbone = OmegaConf.merge(cfg.model.backbone, saved_bb)
        with open_dict(cfg.model):
            for key in ("scaling_factor", "threshold", "use_esm_embeddings", "use_res_depths"):
                if key in saved_model:
                    cfg.model[key] = saved_model[key]
        state = payload.get("state_dict", {})
        # Prefer explicit hparam; else infer from Linear proj weights in state.
        with open_dict(cfg.model.backbone):
            if any(k.endswith(".proj.weight") for k in state):
                cfg.model.backbone.naatt_use_feature_proj = True
            elif "naatt_use_feature_proj" not in cfg.model.backbone:
                cfg.model.backbone.naatt_use_feature_proj = False
        model: BindingSitesWrapper = hydra.utils.instantiate(cfg.model)
        model.load_state_dict(state, strict=True)
        return model

    def _capture_atom_hidden(self, module, inputs, output) -> None:
        self._atom_hidden.append(inputs[0])

    def teardown(self, stage: Optional[str] = None) -> None:
        if hasattr(self, "_hook"):
            self._hook.remove()

    def _per_graph_ligand(
        self, batch, graph_idx: int
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        atom_mask = batch["atom"].batch == graph_idx
        vn_mask = batch["global_node"].batch == graph_idx
        residue_hidden = self._atom_hidden[-1][atom_mask]
        residue_pos = batch["atom"].pos[atom_mask]
        vn_hidden = batch["global_node"].x[vn_mask]  # placeholder; overwritten below
        seg_logits = batch["atom"].y[atom_mask]  # overwritten after forward

        if hasattr(batch, "ligand_coords_gt") and batch.ligand_coords_gt is not None:
            gt = batch.ligand_coords_gt
            init = batch.ligand_coords_init
            if gt.dim() == 3:
                gt = gt[graph_idx]
                init = init[graph_idx]
        else:
            gt = batch["ligand"].ligand_coords.float()
            init = gt.clone()
            if hasattr(batch, "centroid"):
                c = batch.centroid
                if c.dim() > 1:
                    c = c[graph_idx]
                gt = gt - c
                init = init - c
        return residue_hidden, residue_pos, vn_hidden, gt, init, seg_logits

    def forward_batch(self, batch) -> Dict[str, Any]:
        self._atom_hidden.clear()
        pred_seg, pos_vn, x_vn, conf_logits = self.pocket_model(batch)
        outputs = []
        n_graphs = batch["atom"].batch.max().item() + 1
        for g in range(n_graphs):
            residue_hidden, residue_pos, _, gt, init, _ = self._per_graph_ligand(batch, g)
            vn_mask = batch["global_node"].batch == g
            vn_h = x_vn[vn_mask]
            seg_probs = torch.sigmoid(pred_seg[batch["atom"].batch == g].squeeze(-1))
            pocket_mask = seg_probs > 0.3
            if pocket_mask.sum() == 0:
                pocket_mask = torch.ones_like(seg_probs, dtype=torch.bool)
            head_out = self.dock_head(
                residue_hidden,
                residue_pos,
                vn_h,
                init,
                pocket_mask=pocket_mask,
            )
            outputs.append(
                {
                    "pred_coords": head_out.pred_coords,
                    "gt_coords": gt,
                    "dist_map_pred": head_out.dist_map_pred,
                    "residue_pos": residue_pos,
                    "pose_rmsd": self.loss_fn.pose_weight * 0 + 0,  # filled in loss step
                }
            )
        return {"items": outputs, "pred_seg": pred_seg, "conf_logits": conf_logits}

    def _compute_losses(self, batch) -> Tuple[Tensor, Dict[str, float]]:
        out = self.forward_batch(batch)
        pocket_loss = None
        if self.loss_fn.pocket_weight > 0 and hasattr(self.pocket_model, "loss"):
            pocket_dict, _ = self.pocket_model.loss(model=self.pocket_model, batch=batch)
            pocket_loss = sum(pocket_dict.values())
        totals = []
        metrics: Dict[str, float] = {"pose_rmsd": 0.0, "dist_map": 0.0}
        for item in out["items"]:
            loss_out = self.loss_fn(
                item["pred_coords"],
                item["gt_coords"],
                item["dist_map_pred"],
                item["residue_pos"],
                pocket_loss=pocket_loss,
            )
            totals.append(loss_out.total)
            metrics["pose_rmsd"] += float(loss_out.pose_rmsd)
            metrics["dist_map"] += float(loss_out.dist_map)
        n = max(len(totals), 1)
        metrics = {k: v / n for k, v in metrics.items()}
        return torch.stack(totals).mean(), metrics

    def training_step(self, batch, batch_idx: int):
        loss, metrics = self._compute_losses(batch)
        bs = batch["atom"].batch.max().item() + 1
        self.log_dict(
            {f"train/{k}": v for k, v in metrics.items()},
            prog_bar=True,
            batch_size=bs,
        )
        self.log("train/loss", loss, prog_bar=True, batch_size=bs)
        return loss

    def validation_step(self, batch, batch_idx: int):
        loss, metrics = self._compute_losses(batch)
        bs = batch["atom"].batch.max().item() + 1
        self.log_dict(
            {f"val/{k}": v for k, v in metrics.items()},
            prog_bar=True,
            sync_dist=True,
            batch_size=bs,
        )
        self.log("val/loss", loss, prog_bar=True, sync_dist=True, batch_size=bs)
        return loss

    def configure_optimizers(self):
        backbone_params = list(self.pocket_model.backbone.parameters())
        head_params = list(self.dock_head.parameters()) + list(
            p for n, p in self.pocket_model.named_parameters() if not n.startswith("backbone.")
        )
        opt = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": self.hparams.backbone_lr},
                {"params": head_params, "lr": self.hparams.lr},
            ],
            weight_decay=1e-4,
        )
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5)
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sched, "monitor": "val/loss"},
        }

    def predict_pose(self, batch, graph_idx: int = 0, refine: bool = False) -> Tensor:
        self.eval()
        with torch.no_grad():
            out = self.forward_batch(batch)
        item = out["items"][graph_idx]
        pred = item["pred_coords"]
        steps = self.refine_steps if refine else 0
        if steps > 0:
            atom_mask = batch["atom"].batch == graph_idx
            seg_probs = torch.sigmoid(out["pred_seg"][atom_mask].squeeze(-1))
            pocket_mask = seg_probs > 0.3
            if pocket_mask.sum() == 0:
                pocket_mask = torch.ones_like(seg_probs, dtype=torch.bool)
            with torch.enable_grad():
                pred = refine_coords_from_distance_map(
                    pred,
                    item["dist_map_pred"],
                    item["residue_pos"],
                    pocket_mask=pocket_mask,
                    steps=steps,
                )
        return pred.detach()
