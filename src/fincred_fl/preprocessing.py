"""Leakage-safe, client-local preprocessing.

Every statistic (medians, quartiles) is fitted on a client's *training* split
only and then applied to that client's test split. Raw data never leaves the
client, and test data never influences training. Resampling for class
imbalance is applied after the split, to training data only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from .data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET


@dataclass
class ClientPreprocessor:
    medians: Dict[str, float] = field(default_factory=dict)
    scaler: RobustScaler = field(default_factory=RobustScaler)
    fitted: bool = False

    @property
    def feature_names(self) -> List[str]:
        names = list(NUMERIC_FEATURES)
        for col, vocab in CATEGORICAL_FEATURES.items():
            names += [f"{col}={v}" for v in vocab]
        return names

    def _encode(self, df: pd.DataFrame) -> np.ndarray:
        num = df[NUMERIC_FEATURES].astype(float).copy()
        for col in NUMERIC_FEATURES:
            num[col] = num[col].fillna(self.medians[col])
        parts = [num.to_numpy()]
        for col, vocab in CATEGORICAL_FEATURES.items():
            vals = df[col].astype(str).to_numpy()
            parts.append(np.stack([(vals == v).astype(float) for v in vocab], axis=1))
        return np.concatenate(parts, axis=1)

    def fit(self, df: pd.DataFrame) -> "ClientPreprocessor":
        self.medians = {
            c: float(df[c].median()) if df[c].notna().any() else 0.0 for c in NUMERIC_FEATURES
        }
        X = self._encode(df)
        self.scaler.fit(X[:, : len(NUMERIC_FEATURES)])
        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        if not self.fitted:
            raise RuntimeError("Call fit() on training data first")
        X = self._encode(df)
        k = len(NUMERIC_FEATURES)
        X[:, :k] = self.scaler.transform(X[:, :k])
        y = df[TARGET].to_numpy().astype(np.float32)
        return X.astype(np.float32), y


def resample(
    X: np.ndarray, y: np.ndarray, method: str, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Rebalance classes on TRAINING data only."""
    if method == "none":
        return X, y
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    if len(pos) == 0 or len(neg) == 0:
        return X, y
    minority, majority = (pos, neg) if len(pos) < len(neg) else (neg, pos)
    if method == "undersample":
        keep = np.concatenate([minority, rng.choice(majority, len(minority), replace=False)])
    elif method == "oversample":
        keep = np.concatenate([majority, rng.choice(minority, len(majority), replace=True)])
    elif method == "smote":
        try:
            from imblearn.over_sampling import SMOTE
        except ImportError as exc:  # pragma: no cover
            raise ImportError("resampling='smote' needs: pip install fincred-fl[smote]") from exc
        k = max(1, min(5, len(minority) - 1))
        Xr, yr = SMOTE(k_neighbors=k, random_state=seed).fit_resample(X, y.astype(int))
        return Xr.astype(np.float32), yr.astype(np.float32)
    else:
        raise ValueError(f"Unknown resampling method '{method}'")
    keep = rng.permutation(keep)
    return X[keep], y[keep]
