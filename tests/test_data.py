import numpy as np
import pandas as pd
import pytest

from cryptocast.config import DataConfig
from cryptocast.data import DataError, describe_market, load_market, read_pair
from tests.conftest import START


def test_read_pair_sorts_and_removes_duplicate_timestamps(tmp_path):
    rows = [
        (START + 120, 1, 1, 1, 12.0, 3.0),
        (START, 1, 1, 1, 10.0, 1.0),
        (START + 60, 1, 1, 1, 11.0, 2.0),
        (START + 60, 1, 1, 1, 11.5, 2.5),  # same minute again: the later row wins
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "AAA-USD.csv", header=False, index=False)

    bars = read_pair(tmp_path, "AAA-USD")

    assert list(bars.index) == [START, START + 60, START + 120]
    assert list(bars["close"]) == [10.0, 11.5, 12.0]
    assert list(bars["volume"]) == [1.0, 2.5, 3.0]


def test_read_pair_reports_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="AAA-USD"):
        read_pair(tmp_path, "AAA-USD")


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ((START + 1, 1, 1, 1, 10.0, 1.0), "whole minute"),
        ((START, 1, 1, 1, 0.0, 1.0), "non-positive"),
        ((START, 1, 1, 1, 10.0, -1.0), "negative"),
        ((START, 1, 1, 1, None, 1.0), "missing"),
    ],
)
def test_read_pair_rejects_malformed_bars(tmp_path, row, message):
    pd.DataFrame([row]).to_csv(tmp_path / "AAA-USD.csv", header=False, index=False)

    with pytest.raises(DataError, match=message):
        read_pair(tmp_path, "AAA-USD")


def test_market_is_a_regular_one_minute_utc_timeline(write_pair):
    write_pair("AAA-USD", [10, 11, 12, 13, 14], drop=[2])
    directory = write_pair("BBB-USD", [5, 5, 5, 5, 5])

    market = load_market(
        DataConfig(directory=directory, pairs=("AAA-USD", "BBB-USD"), target="AAA-USD")
    )

    assert str(market.index.tz) == "UTC"
    assert (np.diff(market.index.asi8) == np.diff(market.index.asi8)[0]).all()
    assert len(market) == 5
    assert list(market.columns) == [
        "AAA-USD_close",
        "AAA-USD_volume",
        "BBB-USD_close",
        "BBB-USD_volume",
    ]


def test_a_minute_without_a_bar_keeps_the_price_and_has_zero_volume(write_pair):
    directory = write_pair("AAA-USD", [10, 11, 12, 13, 14], volumes=[1, 2, 3, 4, 5], drop=[2])

    market = load_market(DataConfig(directory=directory, pairs=("AAA-USD",), target="AAA-USD"))

    assert list(market["AAA-USD_close"]) == [10, 11, 11, 13, 14]
    assert list(market["AAA-USD_volume"]) == [1, 2, 0, 4, 5]


def test_a_long_gap_is_not_bridged(write_pair):
    closes = np.arange(1.0, 21.0)
    directory = write_pair("AAA-USD", closes, drop=range(5, 15))  # ten minutes missing

    market = load_market(
        DataConfig(directory=directory, pairs=("AAA-USD",), target="AAA-USD", max_gap_minutes=3)
    )

    close = market["AAA-USD_close"].to_numpy()
    assert list(close[5:8]) == [5.0, 5.0, 5.0]  # carried for three minutes
    assert np.isnan(close[8:15]).all()  # then unknown until trading resumes
    assert close[15] == 16.0


def test_zero_gap_tolerance_carries_nothing(write_pair):
    directory = write_pair("AAA-USD", [10, 11, 12], drop=[1])

    market = load_market(
        DataConfig(directory=directory, pairs=("AAA-USD",), target="AAA-USD", max_gap_minutes=0)
    )

    assert np.isnan(market["AAA-USD_close"].iloc[1])


def test_timeline_covers_only_the_period_shared_by_all_pairs(write_pair):
    write_pair("AAA-USD", np.arange(1.0, 11.0))  # minutes 0..9
    directory = write_pair("BBB-USD", np.arange(1.0, 7.0), start=START + 180)  # minutes 3..8

    market = load_market(
        DataConfig(directory=directory, pairs=("AAA-USD", "BBB-USD"), target="AAA-USD")
    )

    assert len(market) == 6
    assert market["AAA-USD_close"].iloc[0] == 4.0
    assert market["BBB-USD_close"].iloc[0] == 1.0


def test_a_price_quoted_just_before_the_shared_period_is_carried_into_it(write_pair):
    write_pair("AAA-USD", [10, 11, 12, 13, 14, 15], drop=[2])  # no bar at minute 2
    directory = write_pair("BBB-USD", [5, 5, 5, 5], start=START + 120)  # starts at minute 2

    market = load_market(
        DataConfig(directory=directory, pairs=("AAA-USD", "BBB-USD"), target="AAA-USD")
    )

    assert market["AAA-USD_close"].iloc[0] == 11.0


def test_pairs_without_a_shared_period_are_rejected(write_pair):
    write_pair("AAA-USD", [1.0, 2.0, 3.0])
    directory = write_pair("BBB-USD", [1.0, 2.0, 3.0], start=START + 6000)

    with pytest.raises(DataError, match="overlapping"):
        load_market(DataConfig(directory=directory, pairs=("AAA-USD", "BBB-USD"), target="AAA-USD"))


def test_describe_market_counts_gaps(write_pair):
    directory = write_pair("AAA-USD", np.arange(1.0, 21.0), drop=range(5, 15))

    summary = describe_market(
        DataConfig(directory=directory, pairs=("AAA-USD",), target="AAA-USD", max_gap_minutes=3)
    )

    assert summary.loc["AAA-USD", "bars"] == 10
    assert summary.loc["AAA-USD", "minutes_without_trade"] == 10
    assert summary.loc["AAA-USD", "minutes_unusable"] == 7
