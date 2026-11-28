"""Chronological splitting and window construction.

A window is `seq_len` consecutive minutes of features; its label belongs to its
last minute. Windows are identified by the row index of that last minute (their
"end"), so the training set is an index array plus one shared feature matrix
until the moment the tensors are actually needed.
"""

from __future__ import annotations

import numpy as np

SPLITS = ("train", "validation", "test")


def chronological_split(
    n_rows: int, validation: float, test: float, purge: int
) -> dict[str, range]:
    """Cut the timeline into train, validation and test, in that order.

    The last `purge` rows of train and of validation are dropped: the label of
    a row looks `purge` minutes ahead, so without this the end of one split
    would be labelled with prices from the next.
    """
    n_test = int(n_rows * test)
    n_validation = int(n_rows * validation)
    n_train = n_rows - n_validation - n_test
    if min(n_train, n_validation, n_test) <= purge:
        raise ValueError("not enough rows for the requested split")

    return {
        "train": range(0, n_train - purge),
        "validation": range(n_train, n_train + n_validation - purge),
        "test": range(n_train + n_validation, n_rows),
    }


def window_ends(row_ok: np.ndarray, label_ok: np.ndarray, seq_len: int, rows: range) -> np.ndarray:
    """Return the end index of every usable window inside `rows`.

    A window ending at row *i* is usable when rows ``i - seq_len + 1 .. i`` all
    lie inside `rows`, all have complete features, and row *i* has a label.
    """
    usable = np.cumsum(row_ok, dtype=np.int64)
    ends = np.arange(rows.start + seq_len - 1, rows.stop, dtype=np.int64)
    if ends.size == 0:
        return ends

    before_window = ends - seq_len
    complete_rows = usable[ends] - np.where(before_window >= 0, usable[before_window], 0)
    return ends[(complete_rows == seq_len) & label_ok[ends]]


def gather_windows(features: np.ndarray, ends: np.ndarray, seq_len: int) -> np.ndarray:
    """Materialise the windows ending at `ends` as ``[n, seq_len, n_features]``."""
    offsets = np.arange(-seq_len + 1, 1, dtype=np.int64)
    return features[ends[:, None] + offsets[None, :]]


def undersample(ends: np.ndarray, labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Drop windows of the larger class at random until both classes are equal.

    Returns the kept ends in time order.
    """
    positive = ends[labels[ends] == 1]
    negative = ends[labels[ends] == 0]
    keep = min(len(positive), len(negative))
    kept = np.concatenate(
        [
            rng.choice(positive, size=keep, replace=False),
            rng.choice(negative, size=keep, replace=False),
        ]
    )
    return np.sort(kept)
