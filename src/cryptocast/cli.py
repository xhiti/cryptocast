"""Command-line interface: ``cryptocast {data,train,evaluate,predict}``."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from cryptocast import __version__
from cryptocast.config import Config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cryptocast",
        description="Short-horizon price-direction forecasting for cryptocurrency pairs.",
    )
    parser.add_argument("--version", action="version", version=f"cryptocast {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    data = commands.add_parser("data", help="summarise the input data and the resulting splits")
    _add_config_options(data)

    train = commands.add_parser("train", help="train a model and score it against the baselines")
    _add_config_options(train)
    train.add_argument("--epochs", type=int, help="override train.epochs")
    train.add_argument("--run-dir", type=Path, help="where to write the run (default: runs/...)")
    train.add_argument("--quiet", action="store_true", help="do not print per-epoch progress")

    evaluate = commands.add_parser("evaluate", help="re-score a finished run")
    evaluate.add_argument("run_dir", type=Path)

    predict = commands.add_parser(
        "predict", help="estimate the direction after the latest window in the data"
    )
    predict.add_argument("run_dir", type=Path)

    return parser


def _add_config_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, help="TOML file; defaults are used if omitted")
    parser.add_argument("--target", help="override data.target, e.g. ETH-USD")


def _load_config(arguments: argparse.Namespace) -> Config:
    config = Config.from_toml(arguments.config) if arguments.config else Config()
    if arguments.target:
        config = dataclasses.replace(
            config, data=dataclasses.replace(config.data, target=arguments.target)
        )
    if getattr(arguments, "epochs", None):
        config = dataclasses.replace(
            config, train=dataclasses.replace(config.train, epochs=arguments.epochs)
        )
    return config


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    # Keep TensorFlow's start-up chatter out of the output unless the user asked for it.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    try:
        if arguments.command == "data":
            _data(_load_config(arguments))
        elif arguments.command == "train":
            _train(_load_config(arguments), arguments.run_dir, quiet=arguments.quiet)
        elif arguments.command == "evaluate":
            _evaluate(arguments.run_dir)
        elif arguments.command == "predict":
            _predict(arguments.run_dir)
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def _data(config: Config) -> None:
    # Imported here so that `cryptocast --help` does not pay for pandas.
    from cryptocast.data import describe_market
    from cryptocast.dataset import build_dataset
    from cryptocast.windows import SPLITS

    print(describe_market(config.data).to_string())
    dataset = build_dataset(config)
    print()
    print(
        f"target {config.data.target}: up after {config.task.horizon} min,"
        f" from {config.task.seq_len} min windows"
    )
    for split in SPLITS:
        ends = dataset.ends[split]
        print(
            f"  {split:<11}{dataset.index[ends[0]]:%Y-%m-%d %H:%M} to"
            f" {dataset.index[ends[-1]]:%Y-%m-%d %H:%M}"
            f"  {len(ends):>7,} windows  {dataset.labels[ends].mean():.1%} up"
        )


def _train(config: Config, run_dir: Path | None, *, quiet: bool) -> None:
    # Imported here so that the other commands do not pay for TensorFlow's start-up.
    from cryptocast.runs import default_run_dir, format_metrics, train

    run_dir = run_dir or default_run_dir(config)
    metrics = train(config, run_dir, verbose=0 if quiet else 2)
    print()
    print(format_metrics(metrics, "test"))
    print(f"\nrun saved to {run_dir}")


def _evaluate(run_dir: Path) -> None:
    from cryptocast.runs import evaluate_run, format_metrics

    metrics = evaluate_run(run_dir)
    print(format_metrics(metrics, "validation"))
    print()
    print(format_metrics(metrics, "test"))


def _predict(run_dir: Path) -> None:
    from cryptocast.runs import predict_latest

    print(json.dumps(predict_latest(run_dir), indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
