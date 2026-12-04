"""End-to-end experiment runner.

Compares, on the same simulated institutions:
  - centralized : all training rows pooled in one place (privacy-violating upper bound)
  - local       : each institution trains alone (no collaboration lower bound)
  - fedavg      : federated averaging
  - fedprox     : FedAvg + proximal term, more stable on non-IID data

Every method is scored on the same per-institution held-out test sets.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from . import __version__
from .config import ExperimentConfig
from .data import TARGET, load_dataset
from .federated import (
    LocalData,
    dp_aggregate,
    get_state,
    local_train,
    predict_proba,
    set_state,
    update_size_bytes,
    weighted_average,
)
from .metrics import classification_metrics, fairness_metrics
from .models import build_model
from .partition import describe_partition, partition_clients
from .preprocessing import ClientPreprocessor, resample


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class ClientSplit:
    train_df: pd.DataFrame
    test_df: pd.DataFrame


def _split_clients(clients: List[pd.DataFrame], test_size: float, seed: int) -> List[ClientSplit]:
    splits = []
    for i, df in enumerate(clients):
        strat = df[TARGET] if df[TARGET].nunique() == 2 and df[TARGET].value_counts().min() >= 2 else None
        tr, te = train_test_split(df, test_size=test_size, random_state=seed + i, stratify=strat)
        splits.append(ClientSplit(tr.reset_index(drop=True), te.reset_index(drop=True)))
    return splits


def _prepare(train_df, test_df, cfg: ExperimentConfig, seed: int,
             pre: Optional[ClientPreprocessor] = None) -> LocalData:
    pre = pre or ClientPreprocessor().fit(train_df)
    X_tr, y_tr = pre.transform(train_df)
    X_te, y_te = pre.transform(test_df)
    X_tr, y_tr = resample(X_tr, y_tr, cfg.train.resampling, seed)
    fair = cfg.fairness
    protected = (test_df[fair.sensitive_feature].to_numpy() < fair.threshold) \
        if fair.sensitive_feature in test_df.columns else np.zeros(len(test_df), bool)
    return LocalData(X_tr, y_tr, X_te, y_te, protected)


def _new_model(cfg: ExperimentConfig, n_features: int, seed: int):
    torch.manual_seed(seed)
    t = cfg.train
    return build_model(t.model, n_features, t.hidden_size, t.num_layers, t.dropout)


def _train_kwargs(cfg: ExperimentConfig, epochs: int) -> Dict[str, Any]:
    t = cfg.train
    return dict(epochs=epochs, lr=t.lr, momentum=t.momentum, optimizer=t.optimizer,
                batch_size=t.batch_size, pos_weight=t.pos_weight)


def _evaluate(models_per_client, datasets: List[LocalData]) -> Dict[str, Any]:
    """models_per_client: one model, or a list with a model per client."""
    per_client, all_y, all_p, all_g = [], [], [], []
    for i, d in enumerate(datasets):
        m = models_per_client[i] if isinstance(models_per_client, list) else models_per_client
        p = predict_proba(m, d.X_test)
        per_client.append({"client": i, **classification_metrics(d.y_test, p)})
        all_y.append(d.y_test); all_p.append(p); all_g.append(d.protected_test)
    y, p, g = np.concatenate(all_y), np.concatenate(all_p), np.concatenate(all_g)
    # Test-size-weighted mean over clients with enough of both classes to score
    # reliably (a client with 1 defaulter in its test set gives a meaningless AUC).
    ok = [c for c in per_client
          if c["n"] * c["positive_rate"] >= 5 and c["n"] * (1 - c["positive_rate"]) >= 5]
    ok = ok or per_client
    w = np.array([c["n"] for c in ok], dtype=float)
    macro = {k: float(np.average([c[k] for c in ok], weights=w))
             for k in ("pr_auc", "roc_auc", "f1", "recall", "precision")}
    macro["clients_scored"] = [c["client"] for c in ok]
    return {
        "pooled": classification_metrics(y, p),
        "client_mean": macro,
        "fairness": fairness_metrics(y, p, g),
        "per_client": per_client,
    }


def _run_centralized(cfg, splits, seed) -> Dict[str, Any]:
    pooled_train = pd.concat([s.train_df for s in splits], ignore_index=True)
    pre = ClientPreprocessor().fit(pooled_train)
    central = _prepare(pooled_train, pooled_train.iloc[:1], cfg, seed, pre)
    test_sets = [_prepare(s.train_df, s.test_df, cfg, seed, pre) for s in splits]
    model = _new_model(cfg, central.X_train.shape[1], seed)
    local_train(model, central.X_train, central.y_train, seed=seed,
                **_train_kwargs(cfg, cfg.train.centralized_epochs))
    return _evaluate(model, test_sets)


def _run_local(cfg, datasets, seed) -> Dict[str, Any]:
    models = []
    for i, d in enumerate(datasets):
        m = _new_model(cfg, d.X_train.shape[1], seed)
        local_train(m, d.X_train, d.y_train, seed=seed + i,
                    **_train_kwargs(cfg, cfg.train.centralized_epochs))
        models.append(m)
    return _evaluate(models, datasets)


def _run_federated(cfg, datasets, seed, algorithm: str) -> Dict[str, Any]:
    t, priv = cfg.train, cfg.privacy
    mu = cfg.strategy.fedprox_mu if algorithm == "fedprox" else 0.0
    global_model = _new_model(cfg, datasets[0].X_train.shape[1], seed)
    rng = np.random.default_rng(seed)
    noise_rng = torch.Generator().manual_seed(seed)
    n_clients = len(datasets)
    per_round = max(1, int(round(t.client_fraction * n_clients)))
    history, bytes_up = [], 0
    for rnd in range(1, t.rounds + 1):
        chosen = sorted(rng.choice(n_clients, per_round, replace=False).tolist())
        g_state = get_state(global_model)
        states, weights = [], []
        for c in chosen:
            local = _new_model(cfg, datasets[c].X_train.shape[1], seed)
            set_state(local, g_state)
            local_train(local, datasets[c].X_train, datasets[c].y_train,
                        prox_mu=mu, global_state=g_state, seed=seed + 1000 * rnd + c,
                        **_train_kwargs(cfg, t.local_epochs))
            s = get_state(local)
            bytes_up += update_size_bytes(s)
            states.append(s); weights.append(datasets[c].num_train)
        if priv.enabled:
            new_state = dp_aggregate(g_state, states, priv.clip_norm, priv.noise_multiplier, noise_rng)
        else:
            new_state = weighted_average(states, weights)
        set_state(global_model, new_state)
        if rnd % t.eval_every == 0 or rnd == t.rounds:
            ev = _evaluate(global_model, datasets)
            history.append({"round": rnd, "clients": chosen,
                            **{k: ev["pooled"][k] for k in ("pr_auc", "roc_auc", "f1", "log_loss")},
                            "client_mean_roc_auc": ev["client_mean"]["roc_auc"]})
    result = _evaluate(global_model, datasets)
    result["history"] = history
    result["communication_bytes_uploaded"] = bytes_up
    return result


def run_experiment(cfg: ExperimentConfig, save: bool = True, verbose: bool = True) -> Dict[str, Any]:
    set_seed(cfg.seed)
    df = load_dataset(cfg.data.source, cfg.data.synthetic_rows, cfg.seed)
    p = cfg.partition
    clients = partition_clients(df, p.method, p.num_clients, p.alpha, p.feature, p.min_samples, cfg.seed)
    splits = _split_clients(clients, cfg.data.local_test_size, cfg.seed)
    datasets = [_prepare(s.train_df, s.test_df, cfg, cfg.seed + i) for i, s in enumerate(splits)]

    results: Dict[str, Any] = {
        "fincred_fl_version": __version__,
        "config": cfg.to_dict(),
        "dataset_rows": int(len(df)),
        "partition": describe_partition(clients).to_dict(orient="records"),
        "runs": {},
    }
    for run in cfg.strategy.runs:
        start = time.time()
        if run == "centralized":
            out = _run_centralized(cfg, splits, cfg.seed)
        elif run == "local":
            out = _run_local(cfg, datasets, cfg.seed)
        elif run in ("fedavg", "fedprox"):
            out = _run_federated(cfg, datasets, cfg.seed, run)
        else:
            raise ValueError(f"Unknown run '{run}'")
        out["seconds"] = round(time.time() - start, 2)
        results["runs"][run] = out
        if verbose:
            m = out["pooled"]
            cm_ = out["client_mean"]
            print(f"[{run:>11}] pooled PR-AUC={m['pr_auc']:.4f} ROC-AUC={m['roc_auc']:.4f} | "
                  f"per-client mean ROC-AUC={cm_['roc_auc']:.4f} | recall={m['recall']:.4f} "
                  f"({out['seconds']}s)")
    if save:
        save_results(results, cfg)
    return results


def summary_table(results: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for run, out in results["runs"].items():
        m, f = out["pooled"], out["fairness"]
        rows.append({
            "run": run,
            **{k: round(m[k], 4) for k in ("pr_auc", "roc_auc", "f1", "precision", "recall",
                                           "accuracy", "log_loss", "brier")},
            "client_mean_pr_auc": round(out["client_mean"]["pr_auc"], 4),
            "client_mean_roc_auc": round(out["client_mean"]["roc_auc"], 4),
            "adverse_rate_ratio": None if f["adverse_rate_ratio"] is None else round(f["adverse_rate_ratio"], 4),
            "equal_opportunity_diff": None if f["equal_opportunity_diff"] is None else round(f["equal_opportunity_diff"], 4),
            "seconds": out["seconds"],
        })
    return pd.DataFrame(rows)


def save_results(results: Dict[str, Any], cfg: ExperimentConfig) -> Path:
    out_dir = Path(cfg.output_dir) / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=float)
    summary_table(results).to_csv(out_dir / "summary.csv", index=False)
    hist = [dict(run=r, **h) for r, o in results["runs"].items() for h in o.get("history", [])]
    if hist:
        pd.DataFrame(hist).drop(columns=["clients"]).to_csv(out_dir / "history.csv", index=False)
        _plot_history(pd.DataFrame(hist), results, out_dir)
    return out_dir


def _plot_history(hist: pd.DataFrame, results: Dict[str, Any], out_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    panels = [("pr_auc", "pooled", "pr_auc", "PR-AUC (all clients' test rows pooled)"),
              ("client_mean_roc_auc", "client_mean", "roc_auc", "ROC-AUC (mean over clients)")]
    for ax, (hcol, section, key, label) in zip(axes, panels):
        for run, g in hist.groupby("run"):
            ax.plot(g["round"], g[hcol], label=run, linewidth=2)
        for run in ("centralized", "local"):
            if run in results["runs"]:
                ax.axhline(results["runs"][run][section][key], linestyle="--", linewidth=1,
                           color="gray" if run == "local" else "black", label=f"{run} (baseline)")
        ax.set_xlabel("Communication round")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].legend(frameon=False)
    fig.suptitle("Federated credit risk: convergence vs. baselines")
    fig.tight_layout()
    fig.savefig(out_dir / "convergence.png", dpi=150)
    plt.close(fig)
