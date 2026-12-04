"""Minimal Python API example.

Run:  python examples/quickstart.py
"""

from fincred_fl import ExperimentConfig, run_experiment
from fincred_fl.simulation import summary_table

cfg = ExperimentConfig(name="api_quickstart")
cfg.data.synthetic_rows = 10000           # or cfg.data.source = "data/credit_risk_dataset.csv"
cfg.partition.method = "dirichlet"        # non-IID institutions
cfg.partition.num_clients = 5
cfg.partition.alpha = 0.3
cfg.train.model = "mlp"
cfg.train.rounds = 10
cfg.train.local_epochs = 1
cfg.train.centralized_epochs = 5
cfg.strategy.runs = ["local", "fedavg", "fedprox"]

results = run_experiment(cfg)
print(summary_table(results).to_string(index=False))
