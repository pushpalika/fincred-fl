# Changelog

## [Unreleased]

## [0.1.0] - 2026-12-04
### Added
- Non-IID institution simulator: `iid`, `dirichlet` (label skew), `by_feature` (specialized lenders), `quantity`
- Client-local, leakage-safe preprocessing (median imputation, RobustScaler, fixed one-hot vocabularies)
- Train-only resampling: undersample, oversample, SMOTE
- Models: tabular LSTM, MLP, logistic regression
- Strategies: FedAvg, FedProx, plus centralized and local-only baselines
- DP-FedAvg style aggregation (update clipping + Gaussian noise)
- Metrics: PR-AUC, ROC-AUC, F1, recall, log loss, Brier; fairness: adverse-rate ratio, equal opportunity, FPR gap
- CLI (`fincred-fl run | synth | partition`), YAML configs, synthetic data generator
- Usage-metrics workflow that archives GitHub traffic and PyPI downloads daily
