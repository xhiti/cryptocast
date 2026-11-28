"""Features, labels and scaling.

Two rules keep the evaluation honest:

* a feature at minute *t* uses information up to and including *t* only;
* scaling statistics come from the training period alone and are then applied,
  unchanged, to validation, test and live data.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
import pandas as pd


def make_features(market: pd.DataFrame, pairs: Sequence[str]) -> pd.DataFrame:
    """Compute the model inputs for every minute.

    For each pair:

    * ``<pair>_return``: log return of the close over the last minute. Log
      returns are additive and roughly symmetric, unlike percentage changes.
    * ``<pair>_volume``: ``log1p`` of the traded volume, which tames its heavy
      right tail and is defined for the zero-volume minutes.

    A feature is NaN wherever the price it depends on is missing, i.e. at the
    start of the timeline and around long gaps.
    """
    columns: dict[str, pd.Series] = {}
    for pair in pairs:
        close = market[f"{pair}_close"]
        log_return = np.log(close).diff()
        columns[f"{pair}_return"] = log_return
        columns[f"{pair}_volume"] = np.log1p(market[f"{pair}_volume"]).where(log_return.notna())
    return pd.DataFrame(columns, index=market.index)


def make_labels(market: pd.DataFrame, target: str, horizon: int) -> pd.Series:
    """Label each minute 1.0 if the target closes strictly higher `horizon` minutes later.

    Unchanged and lower prices are both 0.0. The label is NaN where either
    price is missing, which includes the last `horizon` minutes of the data.
    """
    close = market[f"{target}_close"]
    future = close.shift(-horizon)
    labels = (future > close).astype("float64")
    labels[close.isna() | future.isna()] = np.nan
    return labels.rename("label")


@dataclass(frozen=True)
class Scaler:
    """Standardise features with fixed statistics and clip the result.

    Clipping to ``[-clip, clip]`` standard deviations stops a handful of
    extreme minutes (a flash move, a volume spike) from dominating a window.
    """

    columns: tuple[str, ...]
    mean: tuple[float, ...]
    std: tuple[float, ...]
    clip: float = 5.0

    @classmethod
    def fit(cls, features: pd.DataFrame, clip: float = 5.0) -> Self:
        """Estimate the statistics from `features`, ignoring missing values."""
        values = features.to_numpy(dtype="float64")
        if not np.isfinite(values).any(axis=0).all():
            raise ValueError("cannot fit a scaler on a column without any finite value")
        mean = np.nanmean(values, axis=0)
        std = np.nanstd(values, axis=0)
        std = np.where(std > 0, std, 1.0)  # a constant column is left centred, not divided by 0
        return cls(tuple(features.columns), tuple(mean.tolist()), tuple(std.tolist()), clip)

    def transform(self, features: pd.DataFrame) -> np.ndarray:
        """Return the scaled features as ``float32``; missing values stay NaN."""
        if tuple(features.columns) != self.columns:
            raise ValueError("feature columns differ from the ones the scaler was fitted on")
        values = features.to_numpy(dtype="float64")
        scaled = (values - np.asarray(self.mean)) / np.asarray(self.std)
        return np.clip(scaled, -self.clip, self.clip).astype("float32")

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": list(self.columns),
            "mean": list(self.mean),
            "std": list(self.std),
            "clip": self.clip,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Self:
        return cls(tuple(raw["columns"]), tuple(raw["mean"]), tuple(raw["std"]), raw["clip"])
