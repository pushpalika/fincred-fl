"""fincred-fl: federated learning toolkit for privacy-preserving credit risk modeling.

Builds on: P. Chatterjee and A. Das, "Federated Learning for Privacy-Preserving
Credit Scoring Across Decentralized Financial Institutions."
"""

__version__ = "0.1.0"

from .config import ExperimentConfig, load_config
from .data import load_credit_risk, make_synthetic_credit_risk
from .partition import partition_clients
from .simulation import run_experiment

__all__ = [
    "__version__",
    "ExperimentConfig",
    "load_config",
    "load_credit_risk",
    "make_synthetic_credit_risk",
    "partition_clients",
    "run_experiment",
]
