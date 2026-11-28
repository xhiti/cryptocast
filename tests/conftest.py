"""Shared fixtures: small synthetic markets written in the raw file format."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cryptocast.config import Config, DataConfig, ModelConfig, SplitConfig, TaskConfig, TrainConfig

START = 1_600_000_020  # a whole minute
PAIRS = ("AAA-USD", "BBB-USD")

WritePair = Callable[..., Path]


def random_walk(n: int, seed: int, start_price: float = 100.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return start_price * np.exp(np.cumsum(rng.normal(0.0, 1e-3, n)))


@pytest.fixture
def write_pair(tmp_path: Path) -> WritePair:
    """Write one pair as a headerless CSV: time, low, high, open, close, volume."""

    def _write(
        pair: str,
        closes: Sequence[float],
        *,
        volumes: Sequence[float] | None = None,
        drop: Sequence[int] = (),
        start: int = START,
    ) -> Path:
        closes = np.asarray(closes, dtype="float64")
        volumes = np.ones(len(closes)) if volumes is None else np.asarray(volumes, dtype="float64")
        frame = pd.DataFrame(
            {
                "time": start + 60 * np.arange(len(closes)),
                "low": closes,
                "high": closes,
                "open": closes,
                "close": closes,
                "volume": volumes,
            }
        )
        frame = frame.drop(index=list(drop))
        frame.to_csv(tmp_path / f"{pair}.csv", header=False, index=False)
        return tmp_path

    return _write


@pytest.fixture
def market_dir(write_pair: WritePair) -> Path:
    """Two random-walk pairs, 3,000 minutes, with a few missing minutes."""
    write_pair("AAA-USD", random_walk(3000, seed=1), drop=[10, 11, 500])
    return write_pair("BBB-USD", random_walk(3000, seed=2, start_price=20.0), drop=[42])


@pytest.fixture
def small_config(market_dir: Path) -> Config:
    """A configuration small enough to train in a couple of seconds."""
    return Config(
        data=DataConfig(directory=market_dir, pairs=PAIRS, target="AAA-USD", max_gap_minutes=5),
        task=TaskConfig(seq_len=10, horizon=3),
        split=SplitConfig(validation=0.2, test=0.2),
        model=ModelConfig(lstm_units=(4,), dense_units=4, dropout=0.0),
        train=TrainConfig(epochs=1, batch_size=64, patience=1, seed=7),
    )
