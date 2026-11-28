"""Loading minute bars and aligning several pairs on one regular timeline.

The raw files are exchange candles: one row per minute *in which a trade
happened*. A minute with no trade is simply absent. That has two consequences
this module makes explicit:

* a missing minute means "price unchanged, volume zero", so short gaps can be
  filled without inventing information;
* a long gap is an outage, not a quiet market. Prices are not carried across
  it, and the rows stay missing so that no training window can span it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cryptocast.config import DataConfig

COLUMNS = ("time", "low", "high", "open", "close", "volume")
BAR_SECONDS = 60


class DataError(ValueError):
    """The input files do not look like the minute bars this package expects."""


def read_pair(directory: str | Path, pair: str) -> pd.DataFrame:
    """Read one pair's minute bars.

    Returns a frame indexed by Unix time in seconds, sorted, without duplicate
    timestamps, with the columns ``close`` and ``volume``.
    """
    path = Path(directory) / f"{pair}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"no data file for {pair}: {path}")

    frame = pd.read_csv(path, names=list(COLUMNS), header=None)
    if frame.empty:
        raise DataError(f"{path} is empty")
    if frame.isna().to_numpy().any():
        raise DataError(f"{path} contains missing or non-numeric values")
    if (frame["time"] % BAR_SECONDS != 0).any():
        raise DataError(f"{path} has timestamps that are not on a whole minute")
    if (frame["close"] <= 0).any():
        raise DataError(f"{path} has non-positive prices")
    if (frame["volume"] < 0).any():
        raise DataError(f"{path} has negative volumes")

    # The files are not strictly ordered, so sort before removing duplicates.
    frame = frame.sort_values("time", kind="stable").drop_duplicates("time", keep="last")
    return frame.set_index("time")[["close", "volume"]].astype("float64")


def load_market(config: DataConfig) -> pd.DataFrame:
    """Align every configured pair on a gap-free one-minute UTC timeline.

    The timeline covers the period for which *all* pairs have data. For each
    pair the result holds ``<pair>_close`` and ``<pair>_volume``:

    * a minute without a bar gets volume 0 and the previous close;
    * if more than ``max_gap_minutes`` consecutive minutes are missing, the
      close stays NaN for the rest of that gap.
    """
    bars = {pair: read_pair(config.directory, pair) for pair in config.pairs}

    start = max(frame.index[0] for frame in bars.values())
    end = min(frame.index[-1] for frame in bars.values())
    if start >= end:
        raise DataError("the configured pairs have no overlapping period")
    grid = np.arange(start, end + BAR_SECONDS, BAR_SECONDS, dtype="int64")

    columns: dict[str, pd.Series] = {}
    for pair, frame in bars.items():
        # Start from the pair's own first bar so that a price quoted just before
        # the common period can still be carried into it.
        own_grid = np.arange(frame.index[0], end + BAR_SECONDS, BAR_SECONDS, dtype="int64")
        aligned = frame.reindex(own_grid)
        close = aligned["close"]
        if config.max_gap_minutes > 0:
            close = close.ffill(limit=config.max_gap_minutes)
        columns[f"{pair}_close"] = close.loc[grid]
        columns[f"{pair}_volume"] = aligned["volume"].fillna(0.0).loc[grid]

    market = pd.DataFrame(columns)
    market.index = pd.to_datetime(grid, unit="s", utc=True).rename("time")
    return market


def describe_market(config: DataConfig) -> pd.DataFrame:
    """Summarise each pair: bars on file, coverage of the common timeline, gaps."""
    market = load_market(config)
    rows = []
    for pair in config.pairs:
        bars = read_pair(config.directory, pair)
        on_grid = bars.loc[
            (bars.index >= int(market.index[0].timestamp()))
            & (bars.index <= int(market.index[-1].timestamp()))
        ]
        unusable = market[f"{pair}_close"].isna()
        rows.append(
            {
                "pair": pair,
                "bars": len(bars),
                "first": pd.to_datetime(bars.index[0], unit="s", utc=True),
                "last": pd.to_datetime(bars.index[-1], unit="s", utc=True),
                "minutes_without_trade": len(market) - len(on_grid),
                "minutes_unusable": int(unusable.sum()),
            }
        )
    return pd.DataFrame(rows).set_index("pair")
