# fincred-fl

**Federated learning for privacy-preserving credit risk modeling across financial institutions.**

[![CI](https://github.com/pushpalika/fincred-fl/actions/workflows/ci.yml/badge.svg)](https://github.com/pushpalika/fincred-fl/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/fincred-fl.svg)](https://pypi.org/project/fincred-fl/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
<!-- [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX) -->

Banks, credit unions and fintech lenders each hold only part of the picture of borrower
risk, and privacy rules (GLBA, GDPR, bank secrecy) stop them from pooling customer data.
Federated learning lets them train one shared model while every borrower record stays
inside its own institution: only model weights are exchanged.

`fincred-fl` is a toolkit and benchmark for testing that idea honestly. It simulates
realistic groups of lenders, trains federated models, and always compares them with the
two reference points that matter: **centralized** training (what you could do if pooling
were allowed) and **local-only** training (what each lender can do alone).

It is the open-source continuation of:

> P. Chatterjee and A. Das, *"Federated Learning for Privacy-Preserving Credit Scoring
> Across Decentralized Financial Institutions."* (see [Citation](#citation))

## Features

- **Non-IID lender simulator.** Four ways to split borrowers across institutions:
  `iid`, `dirichlet` (different default rates), `by_feature` (specialized lenders, e.g. one
  focused on education loans), `quantity` (one large bank, several small credit unions).
- **Leakage-safe pipeline.** Imputation, scaling and resampling (undersample, oversample,
  SMOTE) are fitted on each client's *training* rows only. Nothing is resampled before
  the train/test split.
- **Algorithms.** FedAvg, FedProx, plus centralized and local-only baselines on identical
  test sets.
- **Models.** Tabular LSTM (as in the paper), MLP, logistic regression.
- **Differential privacy.** DP-FedAvg style aggregation (per-client update clipping and
  Gaussian noise) to bound any single institution's influence.
- **Imbalance-aware metrics.** PR-AUC, ROC-AUC, recall, F1, log loss, Brier score, both
  pooled and as a per-client average.
- **Fair-lending checks.** Adverse-outcome rate ratio, demographic parity, equal
  opportunity and false-positive-rate gaps for a protected group (default: applicants
  under 25, since age is a protected basis under ECOA / Regulation B).
- **Reproducible.** One YAML file plus a seed fully defines a run. Results are saved as
  JSON, CSV and a convergence plot.

## Install

```bash
pip install fincred-fl              # core
pip install "fincred-fl[smote,plots]"  # + SMOTE and plots
```

From source:

```bash
git clone https://github.com/pushpalika/fincred-fl
cd fincred-fl && pip install -e ".[dev]"
```

## Quickstart (no download needed)

```bash
fincred-fl run --config configs/quickstart.yaml
```

This runs all four methods on a built-in synthetic dataset with the same schema as the
public Kaggle credit risk data, split across 4 lenders with different default rates.
It takes about 15 seconds on a laptop CPU.

![Convergence](docs/images/quickstart_convergence.png)

| Method | PR-AUC (pooled) | ROC-AUC (pooled) | ROC-AUC (mean per lender) | Recall |
|---|---|---|---|---|
| Centralized (pools raw data) | 0.607 | 0.762 | 0.757 | 0.625 |
| Local only (no collaboration) | 0.558 | 0.757 | 0.744 | 0.669 |
| FedAvg | 0.575 | 0.746 | 0.755 | 0.631 |
| FedProx | 0.575 | 0.746 | 0.755 | 0.631 |

_Synthetic data, seed 42, MLP. The numbers show the method works as intended and are
not a claim about real-world performance._ Federated training beats every lender
working alone and recovers most of the gap to centralized training, without moving
any borrower data.

## Use the real Kaggle dataset

1. Download `credit_risk_dataset.csv` from
   [kaggle.com/datasets/laotse/credit-risk-dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset).
2. Save it as `data/credit_risk_dataset.csv`. Datasets are git-ignored and never committed.
3. Run the paper setting (tabular LSTM, 4 non-IID clients, undersampling on training data only):

```bash
fincred-fl run --config configs/credit_risk_lstm.yaml
```

Any CSV with the same columns works, so lenders can run this on their own data.

## Python API

```python
from fincred_fl import ExperimentConfig, run_experiment

cfg = ExperimentConfig(name="my_run")
cfg.partition.method = "by_feature"      # specialized lenders
cfg.partition.feature = "loan_intent"
cfg.partition.num_clients = 6
cfg.privacy.enabled = True               # DP aggregation
results = run_experiment(cfg)
```

Other commands:

```bash
fincred-fl partition --method dirichlet --clients 5 --alpha 0.3   # preview a split
fincred-fl synth --rows 50000 --out synthetic.csv                  # export synthetic data
```

## Outputs

Each run writes to `outputs/<name>/`:

- `results.json`: full config, partition summary, pooled, per-client and fairness metrics, per-round history
- `summary.csv`: one row per method
- `history.csv` and `convergence.png`: federated metrics by communication round

## How the evaluation stays honest

Federated learning papers often report near-perfect scores that disappear on reproduction.
The usual causes are oversampling before the train/test split, scaling with test-set
statistics, and reporting accuracy on imbalanced data. `fincred-fl` prevents these by
design: each lender splits its own rows first, fits every preprocessing step on its
training rows only, and the main metrics are PR-AUC and recall.

## Roadmap

- Personalized FL (FedPer, Ditto) and FedAdam / FedYogi server optimizers
- Privacy accounting (epsilon reporting) via Opacus
- Secure aggregation simulation
- More datasets: German Credit, Give Me Some Credit, Home Credit
- Adverse-action reason codes from SHAP explanations
- Flower integration for deployment across real machines

Suggestions are welcome: open a [feature request](../../issues/new?template=feature_request.yml).

## Using fincred-fl?

Please tell us with an ["I use fincred-fl" issue](../../issues/new?template=i_use_fincred_fl.yml).
With your permission we will list you in [ADOPTERS.md](ADOPTERS.md).

## Citation

If you use this software, please cite it (GitHub's **"Cite this repository"** button
uses [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{chatterjee_das_fincredfl,
  author  = {Chatterjee, Pushpalika and Das, Apurba},
  title   = {fincred-fl: Federated Learning Toolkit for Privacy-Preserving Credit Risk Modeling},
  year    = {2026},
  url     = {https://github.com/pushpalika/fincred-fl},
  version = {0.1.0}
}
```

## Maintainers

Created and led by **Pushpalika Chatterjee**, co-maintained by **Apurba Das**.
See [MAINTAINERS.md](MAINTAINERS.md).

## License

MIT, see [LICENSE](LICENSE).
