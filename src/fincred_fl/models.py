"""Model zoo. All models output one logit per row."""

from __future__ import annotations

import torch
from torch import nn


class TabularLSTM(nn.Module):
    """LSTM over the feature vector, as in the FL-LSTM credit scoring paper.

    Each feature is embedded and treated as one step of a sequence, letting the
    gates learn interactions between features. Replace with a true transaction
    sequence model when you have per-borrower histories.
    """

    def __init__(self, n_features: int, hidden_size: int = 32, num_layers: int = 1,
                 dropout: float = 0.1):
        super().__init__()
        self.embed = nn.Linear(1, hidden_size)
        self.feature_pos = nn.Parameter(torch.zeros(n_features, hidden_size))
        self.lstm = nn.LSTM(
            hidden_size, hidden_size, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = self.embed(x.unsqueeze(-1)) + self.feature_pos  # (B, F, H)
        out, _ = self.lstm(seq)
        return self.head(out[:, -1, :]).squeeze(-1)


class MLP(nn.Module):
    def __init__(self, n_features: int, hidden_size: int = 64, dropout: float = 0.1, **_):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden_size), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class LogisticRegression(nn.Module):
    def __init__(self, n_features: int, **_):
        super().__init__()
        self.linear = nn.Linear(n_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)


def build_model(name: str, n_features: int, hidden_size: int = 32, num_layers: int = 1,
                dropout: float = 0.1) -> nn.Module:
    name = name.lower()
    if name == "lstm":
        return TabularLSTM(n_features, hidden_size, num_layers, dropout)
    if name == "mlp":
        return MLP(n_features, hidden_size, dropout)
    if name == "logreg":
        return LogisticRegression(n_features)
    raise ValueError(f"Unknown model '{name}' (choose lstm, mlp, logreg)")
