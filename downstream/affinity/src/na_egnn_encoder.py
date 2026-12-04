"""Extract protein representations from a frozen NA-EGNN checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import rootutils
import torch
import torch.nn.functional as F
from torch import Tensor

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.utils.constants import RES_IDS  # noqa: E402


@dataclass
class ProteinFeatures:
    pdb_code: str
    folder_id: str
    vn_top1: np.ndarray
    vn_conf_weighted: np.ndarray
    pocket_weighted: np.ndarray
    residue_mean: np.ndarray
    esm_mean: np.ndarray
    seg_probs: np.ndarray
    vn_confidence: np.ndarray
    residue_hidden: np.ndarray
    esm_per_residue: np.ndarray
    res_coords: np.ndarray
    vn_pos_top1: np.ndarray


class NAEGNNFeatureExtractor:
    """Run a frozen NA-EGNN and aggregate node-level embeddings."""

    def __init__(self, model, device: str = "cuda"):
        self.model = model
        self.device = device
        self.model.eval()
        self.model.to(device)
        self._atom_hidden: List[Tensor] = []
        self._hook = model.backbone.head.register_forward_hook(self._capture_head_input)

    def close(self) -> None:
        self._hook.remove()

    def _capture_head_input(self, module, inputs, output) -> None:
        self._atom_hidden.append(inputs[0].detach())

    @classmethod
    def from_checkpoint(cls, ckpt_path: str, device: str = "cuda") -> "NAEGNNFeatureExtractor":
        import hydra
        from lightning.pytorch import LightningModule
        from omegaconf import OmegaConf
        from pathlib import Path

        repo_root = Path(__file__).resolve().parents[3]
        with hydra.initialize_config_dir(
            version_base="1.3",
            config_dir=str(repo_root / "configs"),
        ):
            cfg = hydra.compose(
                config_name="eval",
                overrides=[
                    "experiment=na_egnn",
                    f"ckpt_path={ckpt_path}",
                    "model.compile=false",
                    "model.pred_cycles=1",
                ],
            )

        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        saved = payload.get("hyper_parameters") or {}
        saved_model = OmegaConf.create(saved)
        from src.utils.checkpoint_compat import sanitize_backbone_hparams  # noqa: E402

        if "backbone" in saved_model:
            bb = OmegaConf.to_container(saved_model.backbone, resolve=True)
            if isinstance(bb, dict):
                sanitize_backbone_hparams(bb)
                saved_model.backbone = OmegaConf.create(bb)
            cfg.model.backbone = OmegaConf.merge(cfg.model.backbone, saved_model.backbone)
        for key in ("scaling_factor", "threshold", "use_esm_embeddings", "use_res_depths"):
            if key in saved_model:
                cfg.model[key] = saved_model[key]
        state = payload.get("state_dict", {})
        if any(k.endswith(".proj.weight") for k in state):
            cfg.model.backbone.naatt_use_feature_proj = True

        model: LightningModule = hydra.utils.instantiate(cfg.model)
        model.load_state_dict(state, strict=True)
        return cls(model, device=device)

    @torch.inference_mode()
    def extract_batch(self, batch) -> List[ProteinFeatures]:
        batch = batch.to(self.device)
        self._atom_hidden.clear()

        pred_seg, pos_vn, x_vn, conf_logits = self.model(batch)
        atom_hidden = self._atom_hidden[-1]
        seg_probs = torch.sigmoid(pred_seg.squeeze(-1))
        conf_probs = torch.sigmoid(conf_logits.squeeze(-1))

        outputs: List[ProteinFeatures] = []
        protein_names = batch.protein_name
        for graph_idx, protein_name in enumerate(protein_names):
            atom_mask = batch["atom"].batch == graph_idx
            vn_mask = batch["global_node"].batch == graph_idx

            h_atom = atom_hidden[atom_mask]
            h_vn = x_vn[vn_mask]
            p_seg = seg_probs[atom_mask]
            p_conf = conf_probs[vn_mask]
            hidden_dim = h_atom.shape[-1] if h_atom.numel() else h_vn.shape[-1]

            if h_vn.numel() == 0:
                vn_top1 = torch.zeros(hidden_dim, device=h_atom.device)
                vn_weighted = vn_top1.clone()
                conf_arr = np.zeros((0,), dtype=np.float32)
            else:
                top_idx = torch.argmax(p_conf)
                vn_top1 = h_vn[top_idx]
                weights = p_conf / p_conf.sum().clamp(min=1e-6)
                vn_weighted = (h_vn * weights.unsqueeze(-1)).sum(dim=0)
                conf_arr = p_conf.cpu().numpy().astype(np.float32)

            if h_atom.numel() == 0:
                pocket_weighted = torch.zeros(hidden_dim, device=h_vn.device)
                residue_mean = pocket_weighted.clone()
            else:
                seg_w = p_seg / p_seg.sum().clamp(min=1e-6)
                pocket_weighted = (h_atom * seg_w.unsqueeze(-1)).sum(dim=0)
                residue_mean = h_atom.mean(dim=0)

            x_raw = batch["atom"].x[atom_mask]
            esm_start = len(RES_IDS)
            esm_end = esm_start + 1280
            if x_raw.shape[-1] >= esm_end:
                esm_mean = x_raw[:, esm_start:esm_end].mean(dim=0)
            else:
                esm_mean = x_raw.mean(dim=0)

            pos_atom = batch["atom"].pos[atom_mask]
            if h_vn.numel() == 0:
                vn_pos_top1 = pos_atom.mean(dim=0)
            else:
                vn_pos_top1 = pos_vn[vn_mask][torch.argmax(p_conf)]

            esm_start = len(RES_IDS)
            esm_end = esm_start + 1280
            if x_raw.shape[-1] >= esm_end:
                esm_per_residue = x_raw[:, esm_start:esm_end]
            else:
                esm_per_residue = x_raw

            folder_id = str(protein_name)
            outputs.append(
                ProteinFeatures(
                    pdb_code=folder_id.lower()[:4],
                    folder_id=folder_id,
                    vn_top1=_to_numpy(vn_top1),
                    vn_conf_weighted=_to_numpy(vn_weighted),
                    pocket_weighted=_to_numpy(pocket_weighted),
                    residue_mean=_to_numpy(residue_mean),
                    esm_mean=_to_numpy(esm_mean),
                    seg_probs=p_seg.cpu().numpy().astype(np.float32),
                    vn_confidence=conf_arr,
                    residue_hidden=_to_numpy(h_atom),
                    esm_per_residue=_to_numpy(esm_per_residue),
                    res_coords=_to_numpy(pos_atom),
                    vn_pos_top1=_to_numpy(vn_pos_top1),
                )
            )
        return outputs


def _to_numpy(x: Tensor) -> np.ndarray:
    return x.detach().cpu().numpy().astype(np.float32)


FEATURE_MODES = {
    "morgan_mlp": [],
    "esm_mlp": ["esm_mean"],
    "esm_pocket_mlp": ["__esm_pocket_mean__"],
    "esm_naegnn_mlp": ["esm_mean", "vn_top1", "pocket_weighted"],
    "esm_pocket_naegnn_mlp": ["__esm_pocket_mean__", "vn_top1", "pocket_weighted"],
    "residue_mlp": ["residue_mean"],
    "vn_top1_mlp": ["vn_top1"],
    "vn_weighted_mlp": ["vn_conf_weighted"],
    "pocket_mlp": ["pocket_weighted"],
    "combined_mlp": ["vn_top1", "pocket_weighted"],
}


def compose_feature_vector(
    sample: Dict[str, np.ndarray],
    mode: str,
    *,
    ligand_fp: np.ndarray,
) -> np.ndarray:
    if mode not in FEATURE_MODES:
        raise ValueError(f"Unknown feature mode: {mode}")

    chunks = [ligand_fp]
    for key in FEATURE_MODES[mode]:
        chunks.append(sample[key])
    return np.concatenate(chunks, axis=0).astype(np.float32)
