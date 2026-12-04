"""MLP regressor and evaluation metrics for affinity prediction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class MetricBundle:
    pearson: float
    spearman: float
    rmse: float
    mae: float
    n: int


class AffinityMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 512, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def standardize_train_test(
    x_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std < 1e-6] = 1.0
    return (
        (x_train - mean) / std,
        (x_val - mean) / std,
        (x_test - mean) / std,
        mean,
        std,
    )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> MetricBundle:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if len(y_true) < 2:
        return MetricBundle(0.0, 0.0, float("inf"), float("inf"), len(y_true))
    pearson = float(pearsonr(y_true, y_pred)[0])
    spearman = float(spearmanr(y_true, y_pred)[0])
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    return MetricBundle(pearson, spearman, rmse, mae, len(y_true))


def train_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    hidden: int = 512,
    dropout: float = 0.2,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 128,
    max_epochs: int = 200,
    patience: int = 20,
    device: str = "cuda",
    seed: int = 42,
) -> Tuple[AffinityMLP, Dict[str, float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    x_train_t = torch.from_numpy(x_train).float()
    y_train_t = torch.from_numpy(y_train).float()
    x_val_t = torch.from_numpy(x_val).float().to(device)
    y_val_t = torch.from_numpy(y_val).float().to(device)

    loader = DataLoader(
        TensorDataset(x_train_t, y_train_t),
        batch_size=batch_size,
        shuffle=True,
    )

    model = AffinityMLP(x_train.shape[1], hidden=hidden, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    best_state = None
    best_val_rmse = float("inf")
    stale = 0

    for _ in range(max_epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()

        model.eval()
        with torch.inference_mode():
            val_pred = model(x_val_t).cpu().numpy()
        val_metrics = compute_metrics(y_val, val_pred)
        if val_metrics.rmse < best_val_rmse:
            best_val_rmse = val_metrics.rmse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    history = {
        "best_val_rmse": best_val_rmse,
        "best_val_pearson": compute_metrics(
            y_val, model(x_val_t).detach().cpu().numpy()
        ).pearson,
    }
    return model, history


def train_random_forest(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    seed: int = 42,
    n_estimators: int = 500,
    max_depth: int | None = 32,
) -> RandomForestRegressor:
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    return model
