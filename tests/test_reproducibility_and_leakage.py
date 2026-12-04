"""Guards for the two promises the benchmark makes: same seed gives the same
results, and nothing about the test split is changed by training-time steps."""

import numpy as np
import pandas as pd

from fincred_fl.cli import main
from fincred_fl.config import config_from_dict
from fincred_fl.data import TARGET, make_synthetic_credit_risk
from fincred_fl.partition import partition_clients
from fincred_fl.simulation import _prepare, _split_clients, run_experiment, summary_table


def _small_cfg(tmp_path, **train):
    return config_from_dict({
        "name": "repro", "output_dir": str(tmp_path), "seed": 7,
        "data": {"synthetic_rows": 2000},
        "partition": {"num_clients": 3, "alpha": 1.0},
        "train": {"model": "mlp", "hidden_size": 8, "rounds": 2, "local_epochs": 1,
                  "centralized_epochs": 1, **train},
    })


def test_same_seed_gives_identical_results(tmp_path):
    a = summary_table(run_experiment(_small_cfg(tmp_path), save=False, verbose=False))
    b = summary_table(run_experiment(_small_cfg(tmp_path), save=False, verbose=False))
    pd.testing.assert_frame_equal(a.drop(columns="seconds"), b.drop(columns="seconds"))


def test_resampling_never_touches_test_split(tmp_path):
    cfg = _small_cfg(tmp_path, resampling="oversample")
    df = make_synthetic_credit_risk(2000, seed=7)
    clients = partition_clients(df, num_clients=3, alpha=1.0, seed=7)
    for i, split in enumerate(_split_clients(clients, 0.2, seed=7)):
        local = _prepare(split.train_df, split.test_df, cfg, seed=i)
        # Test labels are exactly the client's held-out rows, in order, unbalanced.
        np.testing.assert_array_equal(local.y_test, split.test_df[TARGET].to_numpy())
        # Training labels were rebalanced to 50/50.
        assert abs(local.y_train.mean() - 0.5) < 1e-6


def test_train_and_test_rows_do_not_overlap():
    df = make_synthetic_credit_risk(2000, seed=3).reset_index().rename(columns={"index": "row_id"})
    clients = partition_clients(df, num_clients=3, alpha=1.0, seed=3)
    for split in _split_clients(clients, 0.2, seed=3):
        assert not set(split.train_df["row_id"]) & set(split.test_df["row_id"])


def test_cli_partition_and_synth(tmp_path, capsys):
    assert main(["partition", "--method", "iid", "--clients", "3"]) == 0
    assert "default_rate" in capsys.readouterr().out
    out = tmp_path / "s.csv"
    assert main(["synth", "--rows", "500", "--out", str(out)]) == 0
    assert len(pd.read_csv(out)) == 500
