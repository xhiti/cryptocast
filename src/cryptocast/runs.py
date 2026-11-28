"""Training, evaluating and using a model, organised around a run directory.

A run directory is self-contained::

    runs/BTC-USD-3m/
        config.json    the exact configuration used
        scaler.json    feature statistics fitted on the training period
        model.keras    the trained network (best validation epoch)
        history.csv    loss and metrics per epoch
        metrics.json   validation and test scores for the model and the baselines
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import keras
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cryptocast.baselines import (
    fit_logistic_regression,
    logistic_probability,
    majority_probability,
    momentum_probability,
)
from cryptocast.config import Config
from cryptocast.dataset import Dataset, build_dataset
from cryptocast.features import Scaler
from cryptocast.metrics import classification_metrics
from cryptocast.model import build_model
from cryptocast.windows import SPLITS, gather_windows, window_ends

MODEL_NAMES = ("lstm", "logistic_regression", "momentum", "majority")


def default_run_dir(config: Config) -> Path:
    return Path("runs") / f"{config.data.target}-{config.task.horizon}m"


def train(config: Config, run_dir: str | Path, *, verbose: int = 1) -> dict[str, Any]:
    """Train on the training period, keep the best validation epoch, score everything."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(config.train.seed)

    dataset = build_dataset(config)
    x_train, y_train = dataset.arrays("train", balance=config.train.balance, seed=config.train.seed)
    x_validation, y_validation = dataset.arrays("validation")

    model = build_model(
        config.task.seq_len, x_train.shape[-1], config.model, config.train.learning_rate
    )
    model.fit(
        x_train,
        y_train,
        validation_data=(x_validation, y_validation),
        epochs=config.train.epochs,
        batch_size=config.train.batch_size,
        shuffle=True,
        verbose=verbose,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_auc",
                mode="max",
                patience=config.train.patience,
                restore_best_weights=True,
            ),
            keras.callbacks.CSVLogger(str(run_dir / "history.csv")),
        ],
    )

    _write_json(run_dir / "config.json", config.to_dict())
    _write_json(run_dir / "scaler.json", dataset.scaler.to_dict())
    model.save(run_dir / "model.keras")

    metrics = evaluate(config, dataset, model)
    _write_json(run_dir / "metrics.json", metrics)
    return metrics


def evaluate(config: Config, dataset: Dataset, model: keras.Model) -> dict[str, Any]:
    """Score the network and the baselines on the validation and test periods."""
    x_train, y_train = dataset.arrays("train", balance=config.train.balance, seed=config.train.seed)
    logistic = fit_logistic_regression(x_train, y_train)
    # The majority baseline must know the real class mix, not the balanced training sample.
    natural_train_labels = dataset.labels[dataset.ends["train"]]

    results: dict[str, Any] = {
        "target": config.data.target,
        "horizon_minutes": config.task.horizon,
        "seq_len": config.task.seq_len,
        "periods": {
            split: {
                "first": dataset.index[dataset.ends[split][0]].isoformat(),
                "last": dataset.index[dataset.ends[split][-1]].isoformat(),
                "windows": len(dataset.ends[split]),
                "positive_rate": float(dataset.labels[dataset.ends[split]].mean()),
            }
            for split in SPLITS
        },
        "training_windows_used": len(y_train),
    }

    for split in ("validation", "test"):
        x, y = dataset.arrays(split)
        probabilities = {
            "lstm": model.predict(x, batch_size=1024, verbose=0).reshape(-1),
            "logistic_regression": logistic_probability(logistic, x),
            "momentum": momentum_probability(dataset, dataset.ends[split], config.task.horizon),
            "majority": majority_probability(natural_train_labels, len(y)),
        }
        results[split] = {
            name: classification_metrics(y, probabilities[name]) for name in MODEL_NAMES
        }
        results[f"{split}_by_day"] = _auc_by_day(
            dataset.index[dataset.ends[split]], y, probabilities
        )
    return results


def _auc_by_day(
    times: pd.DatetimeIndex, y: np.ndarray, probabilities: dict[str, np.ndarray]
) -> list[dict[str, Any]]:
    """ROC AUC of every model for each calendar day (UTC) of a period.

    One number for a whole period can hide a model that is good on a few days
    and useless on the rest; the per-day view shows how steady an edge is.
    """
    days = np.asarray(times.strftime("%Y-%m-%d"))
    rows = []
    for day in np.unique(days):
        selected = days == day
        labels = y[selected]
        both_classes = 0 < labels.sum() < len(labels)
        rows.append(
            {
                "day": str(day),
                "windows": int(selected.sum()),
                "roc_auc": {
                    name: float(roc_auc_score(labels, probabilities[name][selected]))
                    if both_classes
                    else None
                    for name in MODEL_NAMES
                },
            }
        )
    return rows


def evaluate_run(run_dir: str | Path) -> dict[str, Any]:
    """Re-score a finished run from its saved model, scaler and configuration.

    The result replaces the run's ``metrics.json``.
    """
    config, scaler, model = load_run(run_dir)
    dataset = build_dataset(config, scaler=scaler)
    metrics = evaluate(config, dataset, model)
    _write_json(Path(run_dir) / "metrics.json", metrics)
    return metrics


def predict_latest(run_dir: str | Path) -> dict[str, Any]:
    """Estimate the direction after the most recent complete window in the data."""
    config, scaler, model = load_run(run_dir)
    dataset = build_dataset(config, scaler=scaler)

    row_ok = np.isfinite(dataset.features).all(axis=1)
    ends = window_ends(
        row_ok, np.ones(len(row_ok), dtype=bool), config.task.seq_len, range(len(row_ok))
    )
    if ends.size == 0:
        raise ValueError("the data contains no complete window")
    last = ends[-1:]

    window = gather_windows(dataset.features, last, config.task.seq_len)
    probability = float(model.predict(window, verbose=0).reshape(-1)[0])
    return {
        "target": config.data.target,
        "as_of": dataset.index[last[0]].isoformat(),
        "horizon_minutes": config.task.horizon,
        "probability_up": probability,
    }


def load_run(run_dir: str | Path) -> tuple[Config, Scaler, keras.Model]:
    run_dir = Path(run_dir)
    for name in ("config.json", "scaler.json", "model.keras"):
        if not (run_dir / name).exists():
            raise FileNotFoundError(f"{run_dir} is not a finished run: {name} is missing")
    config = Config.from_dict(json.loads((run_dir / "config.json").read_text()))
    scaler = Scaler.from_dict(json.loads((run_dir / "scaler.json").read_text()))
    model = keras.models.load_model(run_dir / "model.keras")
    return config, scaler, model


def format_metrics(metrics: dict[str, Any], split: str = "test") -> str:
    """Render one period's scores as a small fixed-width table."""
    period = metrics["periods"][split]
    lines = [
        f"{metrics['target']}, direction after {metrics['horizon_minutes']} min"
        f" from {metrics['seq_len']} min of history",
        f"{split}: {_minute(period['first'])} to {_minute(period['last'])} UTC,"
        f" {period['windows']:,} windows, {period['positive_rate']:.1%} up",
        "",
        f"{'model':<22}{'roc_auc':>9}{'balanced_acc':>14}{'accuracy':>10}",
    ]
    for name in MODEL_NAMES:
        row = metrics[split][name]
        lines.append(
            f"{name:<22}{_number(row['roc_auc']):>9}"
            f"{_number(row['balanced_accuracy']):>14}{_number(row['accuracy']):>10}"
        )
    return "\n".join(lines)


def _minute(timestamp: str) -> str:
    """Shorten an ISO timestamp to ``YYYY-MM-DD HH:MM``."""
    return timestamp[:16].replace("T", " ")


def _number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")
