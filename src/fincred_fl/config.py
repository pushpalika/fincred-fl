"""Experiment configuration (YAML <-> dataclass)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class DataConfig:
    # "synthetic" or a path to the Kaggle credit_risk_dataset.csv
    source: str = "synthetic"
    synthetic_rows: int = 20000
    # Each institution holds out this share of its own rows for testing.
    local_test_size: float = 0.2


@dataclass
class PartitionConfig:
    # iid | dirichlet | by_feature | quantity
    method: str = "dirichlet"
    num_clients: int = 4
    alpha: float = 0.5  # Dirichlet concentration (smaller = more heterogeneous)
    feature: str = "loan_intent"  # used by method=by_feature
    min_samples: int = 200


@dataclass
class TrainConfig:
    model: str = "lstm"  # lstm | mlp | logreg
    hidden_size: int = 32
    num_layers: int = 1
    dropout: float = 0.1
    optimizer: str = "sgd"  # sgd | adam
    lr: float = 0.01
    momentum: float = 0.9
    batch_size: int = 64
    local_epochs: int = 2
    rounds: int = 30
    eval_every: int = 1
    centralized_epochs: int = 10  # epochs for centralized and local-only baselines
    client_fraction: float = 1.0  # fraction of clients sampled each round
    # none | undersample | oversample | smote  (applied ONLY to local train split)
    resampling: str = "none"
    pos_weight: Optional[float] = None  # None = auto from local class ratio


@dataclass
class StrategyConfig:
    # Which runs to execute. "centralized" and "local" are baselines.
    runs: List[str] = field(default_factory=lambda: ["centralized", "local", "fedavg", "fedprox"])
    fedprox_mu: float = 0.01


@dataclass
class PrivacyConfig:
    enabled: bool = False
    clip_norm: float = 1.0
    noise_multiplier: float = 0.5


@dataclass
class FairnessConfig:
    sensitive_feature: str = "person_age"
    # Rows with sensitive_feature < threshold are the "protected" group.
    threshold: float = 25.0


@dataclass
class ExperimentConfig:
    name: str = "credit_risk_benchmark"
    seed: int = 42
    output_dir: str = "outputs"
    data: DataConfig = field(default_factory=DataConfig)
    partition: PartitionConfig = field(default_factory=PartitionConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    fairness: FairnessConfig = field(default_factory=FairnessConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_SECTIONS = {
    "data": DataConfig,
    "partition": PartitionConfig,
    "train": TrainConfig,
    "strategy": StrategyConfig,
    "privacy": PrivacyConfig,
    "fairness": FairnessConfig,
}


def _build(cls, values: Dict[str, Any]):
    allowed = {f.name for f in fields(cls)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**values)


def config_from_dict(raw: Dict[str, Any]) -> ExperimentConfig:
    raw = dict(raw or {})
    kwargs: Dict[str, Any] = {}
    for key, cls in _SECTIONS.items():
        kwargs[key] = _build(cls, raw.pop(key, {}) or {})
    top_allowed = {"name", "seed", "output_dir"}
    unknown = set(raw) - top_allowed
    if unknown:
        raise ValueError(f"Unknown top-level config keys: {sorted(unknown)}")
    kwargs.update(raw)
    return ExperimentConfig(**kwargs)


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path, "r", encoding="utf-8") as fh:
        return config_from_dict(yaml.safe_load(fh))
