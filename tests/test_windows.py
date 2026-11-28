import numpy as np
import pytest

from cryptocast.windows import chronological_split, gather_windows, undersample, window_ends


def test_split_is_chronological_and_disjoint():
    rows = chronological_split(1000, validation=0.2, test=0.1, purge=0)

    assert rows["train"] == range(0, 700)
    assert rows["validation"] == range(700, 900)
    assert rows["test"] == range(900, 1000)


def test_split_drops_rows_whose_labels_reach_into_the_next_period():
    rows = chronological_split(1000, validation=0.2, test=0.1, purge=5)

    assert rows["train"].stop == 695  # labels of rows 695..699 would use validation prices
    assert rows["validation"] == range(700, 895)
    assert rows["test"] == range(900, 1000)


def test_split_needs_enough_rows():
    with pytest.raises(ValueError, match="not enough rows"):
        chronological_split(20, validation=0.2, test=0.2, purge=10)


def test_every_window_lies_inside_its_rows():
    ok = np.ones(20, dtype=bool)

    ends = window_ends(ok, ok, seq_len=4, rows=range(5, 12))

    assert list(ends) == [8, 9, 10, 11]  # the first window covers rows 5..8


def test_a_window_touching_an_incomplete_row_is_dropped():
    row_ok = np.ones(12, dtype=bool)
    row_ok[5] = False

    ends = window_ends(row_ok, np.ones(12, dtype=bool), seq_len=3, rows=range(0, 12))

    assert list(ends) == [2, 3, 4, 8, 9, 10, 11]  # 5, 6 and 7 would contain row 5


def test_a_window_without_a_label_is_dropped():
    label_ok = np.ones(10, dtype=bool)
    label_ok[[4, 9]] = False

    ends = window_ends(np.ones(10, dtype=bool), label_ok, seq_len=2, rows=range(0, 10))

    assert 4 not in ends
    assert 9 not in ends
    assert 5 in ends  # row 4 may still serve as input


def test_rows_shorter_than_a_window_give_nothing():
    ok = np.ones(10, dtype=bool)

    assert window_ends(ok, ok, seq_len=6, rows=range(0, 5)).size == 0


def test_gather_returns_the_rows_of_each_window_in_time_order():
    features = np.arange(20, dtype="float32").reshape(10, 2)

    windows = gather_windows(features, np.array([2, 9]), seq_len=3)

    assert windows.shape == (2, 3, 2)
    np.testing.assert_array_equal(windows[0], features[0:3])
    np.testing.assert_array_equal(windows[1], features[7:10])


def test_undersampling_equalises_the_classes_using_existing_windows_only():
    labels = np.array([1, 0, 0, 0, 1, 0, 0, 1, 0, 0], dtype="float64")
    ends = np.arange(10)

    kept = undersample(ends, labels, np.random.default_rng(0))

    assert (labels[kept] == 1).sum() == 3
    assert (labels[kept] == 0).sum() == 3
    assert set(kept) <= set(ends)
    assert list(kept) == sorted(kept)


def test_undersampling_is_reproducible_for_a_seed():
    labels = (np.arange(200) % 3 == 0).astype("float64")
    ends = np.arange(200)

    first = undersample(ends, labels, np.random.default_rng(5))
    second = undersample(ends, labels, np.random.default_rng(5))
    other = undersample(ends, labels, np.random.default_rng(6))

    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)
