# Contributing to fincred-fl

Thanks for helping! Contributions of datasets, partition schemes, FL algorithms,
metrics and documentation are all welcome.

## Development setup

```bash
git clone https://github.com/pushpalika/fincred-fl
cd fincred-fl
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

## Rules that keep results trustworthy

1. **No leakage.** Any statistic (median, scaler, encoder, resampler) must be fitted on a
   client's training split only. Never resample before splitting.
2. **Report imbalance-aware metrics.** PR-AUC and recall must accompany accuracy.
3. **Always include baselines.** New algorithms are compared with `centralized` and `local`.
4. **Seeds.** Experiments must be reproducible from the YAML config and seed.

## Pull requests

- One topic per PR, with tests.
- Update `CHANGELOG.md` under "Unreleased".
- By contributing you agree your work is released under the MIT license.

## Using fincred-fl in your work?

Please open an ["I use fincred-fl" issue](../../issues/new?template=i_use_fincred_fl.yml)
and cite it (see `CITATION.cff`). It helps us keep the project funded and maintained.
