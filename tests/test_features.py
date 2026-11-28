import numpy as np
import pandas as pd
import pytest

from cryptocast.features import Scaler, make_features, make_labels


def market(close, volume=None) -> pd.DataFrame:
    close = np.asarray(close, dtype="float64")
    volume = np.ones(len(close)) if volume is None else np.asarray(volume, dtype="float64")
    index = pd.date_range("2018-06-14", periods=len(close), freq="min", tz="UTC")
    return pd.DataFrame({"AAA-USD_close": close, "AAA-USD_volume": volume}, index=index)


def test_return_is_the_log_change_over_one_minute():
    features = make_features(market([100.0, 110.0, 99.0]), ["AAA-USD"])

    returns = features["AAA-USD_return"].to_numpy()
    assert np.isnan(returns[0])
    assert returns[1] == pytest.approx(np.log(110 / 100))
    assert returns[2] == pytest.approx(np.log(99 / 110))


def test_volume_is_log_scaled_and_defined_at_zero():
    features = make_features(market([1.0, 1.0, 1.0], volume=[5.0, 0.0, np.e - 1]), ["AAA-USD"])

    volume = features["AAA-USD_volume"].to_numpy()
    assert volume[1] == 0.0
    assert volume[2] == pytest.approx(1.0)


def test_features_are_missing_around_a_gap_in_prices():
    features = make_features(market([1.0, 2.0, np.nan, np.nan, 3.0, 4.0]), ["AAA-USD"])

    complete = features.notna().all(axis=1).to_numpy()
    # minute 4 has a price again, but no previous price to compute a return from
    assert list(complete) == [False, True, False, False, False, True]


def test_features_never_use_the_future():
    close = np.linspace(100.0, 130.0, 50)
    original = make_features(market(close), ["AAA-USD"])

    changed_close = close.copy()
    changed_close[30:] *= 2.0  # rewrite everything after minute 29
    changed = make_features(market(changed_close), ["AAA-USD"])

    pd.testing.assert_frame_equal(original.iloc[:30], changed.iloc[:30])


def test_label_is_up_only_for_a_strictly_higher_price():
    labels = make_labels(market([10.0, 10.0, 11.0, 10.0, 12.0, 12.0]), "AAA-USD", horizon=2)

    #   minute:        0     1     2     3    4    5
    #   price then:   11    10    12    12    -    -
    assert list(labels[:4]) == [1.0, 0.0, 1.0, 1.0]
    assert labels[4:].isna().all()


def test_unchanged_price_counts_as_not_up():
    labels = make_labels(market([10.0, 10.0, 10.0]), "AAA-USD", horizon=1)

    assert list(labels[:2]) == [0.0, 0.0]


def test_label_is_missing_when_either_price_is_missing():
    labels = make_labels(market([10.0, np.nan, 11.0, 12.0]), "AAA-USD", horizon=1)

    assert np.isnan(labels.iloc[0])  # future price unknown
    assert np.isnan(labels.iloc[1])  # current price unknown
    assert labels.iloc[2] == 1.0


def test_label_depends_only_on_the_price_at_the_horizon():
    close = np.linspace(100.0, 130.0, 50)
    original = make_labels(market(close), "AAA-USD", horizon=3)

    changed_close = close.copy()
    changed_close[40:] = 1.0  # collapse everything from minute 40 on
    changed = make_labels(market(changed_close), "AAA-USD", horizon=3)

    pd.testing.assert_series_equal(original.iloc[:37], changed.iloc[:37])
    assert (changed.iloc[37:40] == 0.0).all()


def test_scaler_standardises_the_data_it_was_fitted_on():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"a": rng.normal(5.0, 2.0, 500), "b": rng.normal(-1.0, 0.1, 500)})

    scaled = Scaler.fit(frame).transform(frame)

    assert scaled.dtype == np.float32
    assert scaled.mean(axis=0) == pytest.approx([0.0, 0.0], abs=1e-5)
    assert scaled.std(axis=0) == pytest.approx([1.0, 1.0], abs=1e-3)


def test_scaler_applies_fixed_statistics_to_new_data():
    train = pd.DataFrame({"a": [0.0, 2.0, 4.0]})
    later = pd.DataFrame({"a": [2.0, 100.0]})

    scaler = Scaler.fit(train)

    assert scaler.mean == (2.0,)
    # the later data does not move the centre: 2.0 is still exactly average
    assert scaler.transform(later)[0, 0] == 0.0


def test_scaler_clips_extreme_values_and_keeps_missing_ones():
    train = pd.DataFrame({"a": [-1.0, 0.0, 1.0]})
    scaler = Scaler.fit(train, clip=3.0)

    scaled = scaler.transform(pd.DataFrame({"a": [1e6, -1e6, np.nan]}))

    assert scaled[0, 0] == 3.0
    assert scaled[1, 0] == -3.0
    assert np.isnan(scaled[2, 0])


def test_scaler_ignores_missing_values_and_survives_constant_columns():
    frame = pd.DataFrame({"a": [1.0, np.nan, 3.0], "constant": [7.0, 7.0, 7.0]})

    scaler = Scaler.fit(frame)

    assert scaler.mean == (2.0, 7.0)
    assert scaler.std[1] == 1.0
    assert scaler.transform(frame)[0, 1] == 0.0


def test_scaler_refuses_different_columns():
    scaler = Scaler.fit(pd.DataFrame({"a": [1.0, 2.0]}))

    with pytest.raises(ValueError, match="columns"):
        scaler.transform(pd.DataFrame({"b": [1.0, 2.0]}))


def test_scaler_refuses_a_column_without_data():
    with pytest.raises(ValueError, match="finite"):
        Scaler.fit(pd.DataFrame({"a": [np.nan, np.nan]}))


def test_scaler_survives_a_round_trip_through_json_data():
    scaler = Scaler.fit(pd.DataFrame({"a": [1.0, 2.0, 4.0], "b": [0.0, 1.0, 0.0]}))

    assert Scaler.from_dict(scaler.to_dict()) == scaler
