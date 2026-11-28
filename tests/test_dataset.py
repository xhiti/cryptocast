import dataclasses

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from cryptocast.baselines import fit_logistic_regression, logistic_probability
from cryptocast.config import Config, DataConfig, SplitConfig, TaskConfig
from cryptocast.data import load_market
from cryptocast.dataset import build_dataset
from tests.conftest import random_walk


def test_windows_have_the_expected_shape_and_no_missing_values(small_config: Config):
    dataset = build_dataset(small_config)

    for split in ("train", "validation", "test"):
        x, y = dataset.arrays(split)
        assert x.shape == (len(dataset.ends[split]), 10, 4)
        assert x.dtype == np.float32
        assert np.isfinite(x).all()
        assert set(np.unique(y)) <= {0.0, 1.0}


def test_feature_names_cover_return_and_volume_of_every_pair(small_config: Config):
    dataset = build_dataset(small_config)

    assert dataset.feature_names == (
        "AAA-USD_return",
        "AAA-USD_volume",
        "BBB-USD_return",
        "BBB-USD_volume",
    )


def test_no_window_or_label_crosses_into_the_next_period(small_config: Config):
    dataset = build_dataset(small_config)
    seq_len, horizon = small_config.task.seq_len, small_config.task.horizon
    train, validation, test = (dataset.ends[name] for name in ("train", "validation", "test"))

    # the price that labels the last training window is older than any validation input
    assert train[-1] + horizon < validation[0] - seq_len + 1
    assert validation[-1] + horizon < test[0] - seq_len + 1


def test_scaler_is_fitted_on_the_training_period_only(small_config: Config):
    market = load_market(small_config.data)
    reference = build_dataset(small_config, market=market)

    # wreck every price of the held-out periods; the training statistics must not notice
    tampered = market.copy()
    first_held_out_row = reference.ends["validation"][0] - small_config.task.seq_len + 1
    close_columns = [name for name in tampered.columns if name.endswith("_close")]
    tampered.iloc[first_held_out_row:, tampered.columns.get_indexer(close_columns)] *= 3.0
    after = build_dataset(small_config, market=tampered)

    assert after.scaler == reference.scaler
    np.testing.assert_array_equal(after.arrays("train")[0], reference.arrays("train")[0])


def test_a_supplied_scaler_is_used_as_is(small_config: Config):
    reference = build_dataset(small_config)
    shifted = dataclasses.replace(
        reference.scaler, mean=tuple(m + 1 for m in reference.scaler.mean)
    )

    dataset = build_dataset(small_config, scaler=shifted)

    assert dataset.scaler == shifted
    assert not np.array_equal(dataset.features, reference.features, equal_nan=True)


def test_balancing_applies_to_the_requested_split_only(small_config: Config):
    dataset = build_dataset(small_config)

    _, balanced = dataset.arrays("train", balance="undersample", seed=1)
    _, natural = dataset.arrays("validation")

    assert balanced.mean() == 0.5
    assert len(natural) == len(dataset.ends["validation"])


def test_unknown_balance_mode_is_rejected(small_config: Config):
    with pytest.raises(ValueError, match="balance"):
        build_dataset(small_config).arrays("train", balance="smote")


def test_windows_never_span_a_long_gap(write_pair):
    closes = random_walk(600, seed=3)
    directory = write_pair("AAA-USD", closes, drop=range(300, 340))
    config = Config(
        data=DataConfig(
            directory=directory, pairs=("AAA-USD",), target="AAA-USD", max_gap_minutes=5
        ),
        task=TaskConfig(seq_len=10, horizon=2),
        split=SplitConfig(validation=0.1, test=0.1),
    )

    dataset = build_dataset(config)

    # minutes 305..339 have no usable price; the first return afterwards is at 341
    for end in dataset.ends["train"]:
        window = range(end - 9, end + 1)
        assert not (set(window) & set(range(305, 341)))


def test_a_split_without_windows_is_an_error(write_pair):
    directory = write_pair("AAA-USD", random_walk(200, seed=4))
    config = Config(
        data=DataConfig(directory=directory, pairs=("AAA-USD",), target="AAA-USD"),
        task=TaskConfig(seq_len=60, horizon=3),
        split=SplitConfig(validation=0.1, test=0.1),
    )

    with pytest.raises(ValueError, match="no usable window"):
        build_dataset(config)


def test_pipeline_finds_no_signal_in_pure_noise(write_pair):
    """Leak detector: on random walks nothing is predictable, so AUC must stay near 0.5.

    If features or scaling ever leaked future prices into the inputs, a linear
    model would pick that up immediately and this test would fail.
    """
    write_pair("AAA-USD", random_walk(30_000, seed=11))
    directory = write_pair("BBB-USD", random_walk(30_000, seed=12))
    config = Config(
        data=DataConfig(directory=directory, pairs=("AAA-USD", "BBB-USD"), target="AAA-USD"),
        task=TaskConfig(seq_len=10, horizon=3),
        split=SplitConfig(validation=0.15, test=0.15),
    )
    dataset = build_dataset(config)
    x_train, y_train = dataset.arrays("train")
    x_test, y_test = dataset.arrays("test")

    model = fit_logistic_regression(x_train, y_train)
    auc = roc_auc_score(y_test, logistic_probability(model, x_test))

    assert auc == pytest.approx(0.5, abs=0.04)
