"""Train / evaluate frozen-protein + ligand FP MLP."""

from __future__ import annotations

from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from metrics import enrichment_factor, roc_auc
from vs_common import VSSample
from vs_mlp_model import Standardizer, VSMLP


def train_one(
    model: VSMLP,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: str,
    epochs: int,
    lr: float,
    weight_decay: float,
) -> VSMLP:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_state = None
    best_auc = -1.0

    for _ in range(epochs):
        model.train()
        for p, l, y in train_loader:
            p, l, y = p.to(device), l.to(device), y.to(device)
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(p, l), y)
            loss.backward()
            opt.step()

        model.eval()
        scores, labels = [], []
        with torch.no_grad():
            for p, l, y in val_loader:
                p, l = p.to(device), l.to(device)
                logits = model(p, l)
                scores.extend((-logits).cpu().numpy().tolist())
                labels.extend(y.numpy().tolist())
        if len(set(labels)) > 1:
            auc = roc_auc(scores, labels)
            if auc > best_auc:
                best_auc = auc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def evaluate_samples(
    model: VSMLP,
    samples: List[VSSample],
    prot_std: Standardizer,
    lig_std: Standardizer,
    device: str,
) -> dict:
    model.eval()
    p = prot_std.transform(np.stack([s.protein_vec for s in samples], axis=0))
    l = lig_std.transform(np.stack([s.ligand_fp for s in samples], axis=0))
    y = np.array([s.label for s in samples], dtype=int)
    with torch.no_grad():
        logits = model(
            torch.from_numpy(p).to(device),
            torch.from_numpy(l).to(device),
        )
        scores = (-logits).cpu().numpy()

    return {
        "n": len(y),
        "n_active": int(y.sum()),
        "roc_auc": float(roc_auc(scores, y)),
        "ef_1": float(enrichment_factor(scores, y, 1.0)),
        "ef_5": float(enrichment_factor(scores, y, 5.0)),
    }