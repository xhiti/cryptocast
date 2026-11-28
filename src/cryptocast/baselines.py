"""Reference models the network has to beat to be worth its cost.

A deep model that cannot outperform these is not adding anything:

* **majority** always predicts the more frequent training class;
* **momentum** predicts "up" when the target rose over the last `horizon`
  minutes, i.e. it assumes the recent move continues;
* **logistic regression** is a linear model on exactly the same windows the
  network sees, flattened.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from cryptocast.dataset import Dataset


def majority_probability(y_train: np.ndarray, n: int) -> np.ndarray:
    """Predict the training share of the positive class for every sample."""
    return np.full(n, float(np.mean(y_train)))


def momentum_probability(dataset: Dataset, ends: np.ndarray, horizon: int) -> np.ndarray:
    """Map the target's move over the last `horizon` minutes to a pseudo-probability.

    The value is above 0.5 exactly when the price rose, so thresholding at 0.5
    gives the "recent move continues" rule, while the ranking of the values
    gives its ROC AUC.
    """
    close = dataset.target_close
    recent_return = np.nan_to_num(np.log(close[ends] / close[ends - horizon]))
    scale = np.std(recent_return)
    scale = scale if scale > 0 else 1.0
    return 1.0 / (1.0 + np.exp(-recent_return / scale))


def fit_logistic_regression(x_train: np.ndarray, y_train: np.ndarray) -> LogisticRegression:
    """Fit a linear classifier on the flattened windows."""
    model = LogisticRegression(max_iter=300)
    model.fit(x_train.reshape(len(x_train), -1), y_train.astype(int))
    return model


def logistic_probability(model: LogisticRegression, x: np.ndarray) -> np.ndarray:
    return model.predict_proba(x.reshape(len(x), -1))[:, 1]
