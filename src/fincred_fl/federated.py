"""Federated learning core: clients, aggregation (FedAvg / FedProx), and DP.

Only model weights travel between clients and the server. The server never
sees borrower rows.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

State = Dict[str, torch.Tensor]


@dataclass
class LocalData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    protected_test: np.ndarray

    @property
    def num_train(self) -> int:
        return len(self.y_train)


def get_state(model: nn.Module) -> State:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def set_state(model: nn.Module, state: State) -> None:
    model.load_state_dict(state)


def predict_proba(model: nn.Module, X: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + batch_size]))).numpy())
    return np.concatenate(out) if out else np.array([])


def local_train(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int,
    lr: float,
    momentum: float,
    optimizer: str = "sgd",
    batch_size: int,
    pos_weight: Optional[float],
    prox_mu: float = 0.0,
    global_state: Optional[State] = None,
    seed: int = 0,
) -> nn.Module:
    """Train on one client's data. prox_mu > 0 adds the FedProx proximal term."""
    torch.manual_seed(seed)
    if pos_weight is None:
        n_pos = float(y.sum())
        pos_weight = (len(y) - n_pos) / n_pos if n_pos > 0 else 1.0
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pos_weight)))
    if optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    elif optimizer == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    else:
        raise ValueError(f"Unknown optimizer '{optimizer}'")
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
        batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    anchor = None
    if prox_mu > 0 and global_state is not None:
        anchor = {n: global_state[n] for n, _ in model.named_parameters()}
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            if anchor is not None:
                prox = sum(((p - anchor[n]) ** 2).sum() for n, p in model.named_parameters())
                loss = loss + 0.5 * prox_mu * prox
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
    return model


def weighted_average(states: List[State], weights: List[float]) -> State:
    """FedAvg: average client weights in proportion to their training size."""
    total = float(sum(weights))
    out: State = {}
    for key in states[0]:
        if not torch.is_floating_point(states[0][key]):
            out[key] = states[0][key].clone()
            continue
        out[key] = sum(s[key] * (w / total) for s, w in zip(states, weights))
    return out


def dp_aggregate(global_state: State, client_states: List[State], clip_norm: float,
                 noise_multiplier: float, rng: torch.Generator) -> State:
    """DP-FedAvg style aggregation (McMahan et al., 2018).

    Each client's update is clipped to L2 norm `clip_norm`, updates are averaged
    with equal weight, and Gaussian noise with std noise_multiplier * clip_norm / n
    is added. This bounds each institution's influence on the global model.
    NOTE: no privacy accounting (epsilon) is computed here; use a dedicated
    accountant (e.g. Opacus or Google's dp_accounting) before making claims.
    """
    keys = [k for k in global_state if torch.is_floating_point(global_state[k])]
    deltas = []
    for s in client_states:
        d = {k: s[k] - global_state[k] for k in keys}
        norm = torch.sqrt(sum((v ** 2).sum() for v in d.values()))
        scale = min(1.0, clip_norm / (float(norm) + 1e-12))
        deltas.append({k: v * scale for k, v in d.items()})
    n = len(deltas)
    new_state = {k: v.clone() for k, v in global_state.items()}
    sigma = noise_multiplier * clip_norm / n
    for k in keys:
        mean = sum(d[k] for d in deltas) / n
        noise = torch.normal(0.0, sigma, size=mean.shape, generator=rng)
        new_state[k] = global_state[k] + mean + noise
    return new_state


def update_size_bytes(state: State) -> int:
    return int(sum(v.numel() * v.element_size() for v in state.values()))


def clone_model(model: nn.Module) -> nn.Module:
    return copy.deepcopy(model)
