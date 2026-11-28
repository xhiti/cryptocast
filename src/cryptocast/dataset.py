"""Turning raw bars into train, validation and test windows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cryptocast.config import Config
from cryptocast.data import load_market
from cryptocast.features import Scaler, make_features, make_labels
from cryptocast.windows import (
    SPLITS,
    chronological_split,
    gather_windows,
    undersample,
    window_ends,
)


@dataclass(frozen=True)
class Dataset:
    """Scaled features for every minute plus the usable windows of each split."""

    index: pd.DatetimeIndex
    features: np.ndarray
    """Scaled inputs, ``[n_minutes, n_features]``; NaN where data is missing."""
    labels: np.ndarray
    """1.0 / 0.0 per minute; NaN where the label is undefined."""
    target_close: np.ndarray
    """Close of the target pair, for baselines that work on prices."""
    feature_names: tuple[str, ...]
    seq_len: int
    ends: dict[str, np.ndarray]
    """Row index of the last minute of every usable window, per split."""
    scaler: Scaler

    def arrays(
        self, split: str, *, balance: str = "none", seed: int = 0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(x, y)`` for one split.

        `balance="undersample"` equalises the classes and is meant for training
        only: held-out data must keep its natural class mix to be a fair test.
        """
        ends = self.split_ends(split, balance=balance, seed=seed)
        x = gather_windows(self.features, ends, self.seq_len)
        y = self.labels[ends].astype("float32")
        return x, y

    def split_ends(self, split: str, *, balance: str = "none", seed: int = 0) -> np.ndarray:
        ends = self.ends[split]
        if balance == "undersample":
            ends = undersample(ends, self.labels, np.random.default_rng(seed))
        elif balance != "none":
            raise ValueError(f"unknown balance mode {balance!r}")
        return ends


def build_dataset(
    config: Config, *, market: pd.DataFrame | None = None, scaler: Scaler | None = None
) -> Dataset:
    """Load, featurise, split and scale the data described by `config`.

    Pass `scaler` to reuse the statistics of an earlier run (evaluation,
    prediction); otherwise they are fitted on the training period.
    """
    if market is None:
        market = load_market(config.data)

    features = make_features(market, config.data.pairs)
    labels = make_labels(market, config.data.target, config.task.horizon)

    rows = chronological_split(
        len(market),
        config.split.validation,
        config.split.test,
        purge=config.task.horizon,
    )
    if scaler is None:
        scaler = Scaler.fit(features.iloc[rows["train"].start : rows["train"].stop])

    scaled = scaler.transform(features)
    row_ok = np.isfinite(scaled).all(axis=1)
    label_values = labels.to_numpy()
    label_ok = np.isfinite(label_values)

    ends = {
        split: window_ends(row_ok, label_ok, config.task.seq_len, rows[split]) for split in SPLITS
    }
    for split, split_ends in ends.items():
        if split_ends.size == 0:
            raise ValueError(f"the {split} split contains no usable window")

    return Dataset(
        index=market.index,
        features=scaled,
        labels=label_values,
        target_close=market[f"{config.data.target}_close"].to_numpy(),
        feature_names=tuple(features.columns),
        seq_len=config.task.seq_len,
        ends=ends,
        scaler=scaler,
    )
