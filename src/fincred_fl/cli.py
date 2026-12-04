"""Command line interface: `fincred-fl run|synth|partition`."""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .config import ExperimentConfig, load_config
from .data import load_dataset, make_synthetic_credit_risk
from .partition import describe_partition, partition_clients
from .simulation import run_experiment, summary_table


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="fincred-fl", description=__doc__)
    parser.add_argument("--version", action="version", version=f"fincred-fl {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run a benchmark experiment from a YAML config")
    run.add_argument("--config", help="Path to YAML config (defaults used if omitted)")
    run.add_argument("--data", help="Override data.source (path to CSV or 'synthetic')")
    run.add_argument("--rounds", type=int, help="Override train.rounds")
    run.add_argument("--output-dir", help="Override output_dir")

    syn = sub.add_parser("synth", help="Write a synthetic credit-risk CSV")
    syn.add_argument("--rows", type=int, default=20000)
    syn.add_argument("--seed", type=int, default=42)
    syn.add_argument("--out", default="synthetic_credit_risk.csv")

    part = sub.add_parser("partition", help="Preview how data is split across institutions")
    part.add_argument("--data", default="synthetic")
    part.add_argument("--method", default="dirichlet")
    part.add_argument("--clients", type=int, default=4)
    part.add_argument("--alpha", type=float, default=0.5)
    part.add_argument("--feature", default="loan_intent")

    args = parser.parse_args(argv)

    if args.command == "run":
        cfg = load_config(args.config) if args.config else ExperimentConfig()
        if args.data:
            cfg.data.source = args.data
        if args.rounds:
            cfg.train.rounds = args.rounds
        if args.output_dir:
            cfg.output_dir = args.output_dir
        results = run_experiment(cfg)
        print("\n" + summary_table(results).to_string(index=False))
        print(f"\nSaved to {cfg.output_dir}/{cfg.name}/")
    elif args.command == "synth":
        make_synthetic_credit_risk(args.rows, args.seed).to_csv(args.out, index=False)
        print(f"Wrote {args.rows} rows to {args.out}")
    elif args.command == "partition":
        df = load_dataset(args.data)
        clients = partition_clients(df, args.method, args.clients, args.alpha, args.feature)
        print(describe_partition(clients).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
