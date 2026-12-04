"""Simulate how borrowers are spread across financial institutions.

Real banks hold very different portfolios (non-IID data). These partitioners
reproduce common kinds of heterogeneity so methods can be compared fairly.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from .data import TARGET


def _check(parts: List[np.ndarray], min_samples: int) -> List[np.ndarray]:
    sizes = [len(p) for p in parts]
    if min(sizes) < min_samples:
        raise ValueError(
            f"A client received {min(sizes)} rows (< min_samples={min_samples}). "
            "Use fewer clients, a larger alpha, or more data."
        )
    return parts


def iid(df: pd.DataFrame, num_clients: int, rng: np.random.Generator) -> List[np.ndarray]:
    idx = rng.permutation(len(df))
    return [np.sort(p) for p in np.array_split(idx, num_clients)]


def dirichlet_label_skew(
    df: pd.DataFrame, num_clients: int, alpha: float, rng: np.random.Generator
) -> List[np.ndarray]:
    """Each client's share of every class is drawn from Dirichlet(alpha)."""
    buckets: List[list] = [[] for _ in range(num_clients)]
    for label in sorted(df[TARGET].unique()):
        idx = rng.permutation(np.where(df[TARGET].to_numpy() == label)[0])
        props = rng.dirichlet(np.full(num_clients, alpha))
        cuts = (np.cumsum(props) * len(idx)).astype(int)[:-1]
        for c, chunk in enumerate(np.split(idx, cuts)):
            buckets[c].extend(chunk.tolist())
    return [np.sort(np.array(b, dtype=int)) for b in buckets]


def by_feature(
    df: pd.DataFrame, num_clients: int, feature: str, rng: np.random.Generator
) -> List[np.ndarray]:
    """Institutions specialize: each category of `feature` mostly goes to one client.

    80% of a category's rows go to its "home" client and 20% are spread over
    the others, like a student-loan lender that also does some personal loans.
    """
    if feature not in df.columns:
        raise ValueError(f"Partition feature '{feature}' not in dataset")
    values = df[feature]
    if pd.api.types.is_numeric_dtype(values):
        values = pd.qcut(values.rank(method="first"), q=num_clients, labels=False)
    cats = sorted(pd.unique(values.astype(str)))
    home = {cat: i % num_clients for i, cat in enumerate(cats)}
    buckets: List[list] = [[] for _ in range(num_clients)]
    for cat in cats:
        idx = rng.permutation(np.where(values.astype(str).to_numpy() == cat)[0])
        n_home = int(0.8 * len(idx))
        buckets[home[cat]].extend(idx[:n_home].tolist())
        others = [c for c in range(num_clients) if c != home[cat]] or [home[cat]]
        for j, chunk in enumerate(np.array_split(idx[n_home:], len(others))):
            buckets[others[j]].extend(chunk.tolist())
    return [np.sort(np.array(b, dtype=int)) for b in buckets]


def quantity_skew(
    df: pd.DataFrame, num_clients: int, alpha: float, rng: np.random.Generator
) -> List[np.ndarray]:
    """Same label mix, very different sizes (a big bank vs small credit unions)."""
    idx = rng.permutation(len(df))
    props = rng.dirichlet(np.full(num_clients, alpha))
    cuts = (np.cumsum(props) * len(idx)).astype(int)[:-1]
    return [np.sort(p) for p in np.split(idx, cuts)]


def partition_clients(
    df: pd.DataFrame,
    method: str = "dirichlet",
    num_clients: int = 4,
    alpha: float = 0.5,
    feature: str = "loan_intent",
    min_samples: int = 50,
    seed: int = 42,
) -> List[pd.DataFrame]:
    """Split `df` into one DataFrame per simulated institution."""
    if num_clients < 1:
        raise ValueError("num_clients must be >= 1")
    rng = np.random.default_rng(seed)
    df = df.reset_index(drop=True)
    if method == "iid":
        parts = iid(df, num_clients, rng)
    elif method == "dirichlet":
        parts = dirichlet_label_skew(df, num_clients, alpha, rng)
    elif method == "by_feature":
        parts = by_feature(df, num_clients, feature, rng)
    elif method == "quantity":
        parts = quantity_skew(df, num_clients, alpha, rng)
    else:
        raise ValueError(f"Unknown partition method '{method}'")
    parts = _check(parts, min_samples)
    return [df.iloc[p].reset_index(drop=True) for p in parts]


def describe_partition(clients: List[pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for i, c in enumerate(clients):
        rows.append(
            {"client": i, "rows": len(c), "default_rate": round(float(c[TARGET].mean()), 4)}
        )
    return pd.DataFrame(rows)
