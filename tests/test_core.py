import numpy as np
import pandas as pd
import pytest
import torch

from fincred_fl.config import ExperimentConfig, config_from_dict
from fincred_fl.data import ALL_COLUMNS, TARGET, make_synthetic_credit_risk, validate_schema
from fincred_fl.federated import dp_aggregate, weighted_average
from fincred_fl.metrics import classification_metrics, fairness_metrics
from fincred_fl.models import build_model
from fincred_fl.partition import partition_clients
from fincred_fl.preprocessing import ClientPreprocessor, resample
from fincred_fl.simulation import run_experiment


@pytest.fixture(scope="module")
def df():
    return make_synthetic_credit_risk(4000, seed=0)


def test_synthetic_schema_and_default_rate(df):
    validate_schema(df)
    assert list(df.columns) == ALL_COLUMNS
    assert 0.1 < df[TARGET].mean() < 0.4
    assert df["loan_int_rate"].isna().any()  # exercises imputation


@pytest.mark.parametrize("method", ["iid", "dirichlet", "by_feature", "quantity"])
def test_partition_is_disjoint_and_complete(df, method):
    clients = partition_clients(df, method=method, num_clients=4, alpha=2.0, min_samples=10)
    assert len(clients) == 4
    assert sum(len(c) for c in clients) == len(df)


def test_dirichlet_small_alpha_is_more_heterogeneous(df):
    def spread(alpha):
        rates = [c[TARGET].mean() for c in partition_clients(df, "dirichlet", 4, alpha, min_samples=1, seed=1)]
        return np.std(rates)
    assert spread(0.3) > spread(100.0)


def test_preprocessor_fits_on_train_only(df):
    train, test = df.iloc[:3000], df.iloc[3000:].copy()
    pre = ClientPreprocessor().fit(train)
    before = dict(pre.medians)
    test.loc[:, "person_income"] = 1e9  # extreme test values must not change fitted stats
    X, y = pre.transform(test)
    assert pre.medians == before
    assert X.shape[1] == len(pre.feature_names)
    assert not np.isnan(X).any()


@pytest.mark.parametrize("method", ["undersample", "oversample", "smote"])
def test_resampling_balances(method):
    X = np.random.rand(200, 3).astype(np.float32)
    y = np.array([1] * 20 + [0] * 180, dtype=np.float32)
    Xr, yr = resample(X, y, method)
    assert abs(yr.mean() - 0.5) < 1e-6


@pytest.mark.parametrize("name", ["lstm", "mlp", "logreg"])
def test_models_output_one_logit_per_row(name):
    m = build_model(name, n_features=10)
    assert m(torch.randn(7, 10)).shape == (7,)


def test_weighted_average_is_weighted():
    a = {"w": torch.zeros(2)}
    b = {"w": torch.ones(2)}
    out = weighted_average([a, b], [1, 3])
    assert torch.allclose(out["w"], torch.full((2,), 0.75))


def test_dp_clips_update_norm():
    g = {"w": torch.zeros(4)}
    big = {"w": torch.full((4,), 100.0)}
    out = dp_aggregate(g, [big], clip_norm=1.0, noise_multiplier=0.0, rng=torch.Generator().manual_seed(0))
    assert torch.linalg.norm(out["w"]) == pytest.approx(1.0, rel=1e-4)


def test_metrics_and_fairness():
    y = np.array([0, 0, 1, 1, 0, 1])
    p = np.array([0.1, 0.6, 0.8, 0.4, 0.2, 0.9])
    m = classification_metrics(y, p)
    assert 0 <= m["pr_auc"] <= 1 and m["n"] == 6
    f = fairness_metrics(y, p, np.array([1, 1, 1, 0, 0, 0]))
    assert f["protected_share"] == 0.5
    assert f["demographic_parity_diff"] == pytest.approx(2 / 3 - 1 / 3)


def test_config_rejects_unknown_keys():
    with pytest.raises(ValueError):
        config_from_dict({"train": {"not_a_key": 1}})


def test_end_to_end_small(tmp_path):
    cfg = config_from_dict({
        "name": "t", "output_dir": str(tmp_path),
        "data": {"synthetic_rows": 2000},
        "partition": {"num_clients": 3, "alpha": 1.0},
        "train": {"model": "lstm", "hidden_size": 8, "rounds": 2, "local_epochs": 1, "centralized_epochs": 1},
        "privacy": {"enabled": True},
    })
    res = run_experiment(cfg, verbose=False)
    assert set(res["runs"]) == {"centralized", "local", "fedavg", "fedprox"}
    assert len(res["runs"]["fedavg"]["history"]) == 2
    assert (tmp_path / "t" / "results.json").exists()
    assert (tmp_path / "t" / "summary.csv").exists()
