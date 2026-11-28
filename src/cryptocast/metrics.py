"""Classification metrics reported for every model and baseline."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score, log_loss, roc_auc_score


def classification_metrics(
    y_true: np.ndarray, probability: np.ndarray, threshold: float = 0.5
) -> dict[str, float | int | None]:
    """Score predicted probabilities of the positive class against the truth.

    * ``accuracy`` depends on the class mix: always predicting the larger class
      already scores its share.
    * ``balanced_accuracy`` is the mean recall of both classes; 0.5 is chance.
    * ``roc_auc`` does not depend on the threshold or the class mix; 0.5 is
      chance. It is None when only one class is present.
    """
    y_true = np.asarray(y_true).astype(int)
    probability = np.asarray(probability, dtype="float64").reshape(-1)
    predicted = (probability >= threshold).astype(int)

    tp = int(((predicted == 1) & (y_true == 1)).sum())
    tn = int(((predicted == 0) & (y_true == 0)).sum())
    fp = int(((predicted == 1) & (y_true == 0)).sum())
    fn = int(((predicted == 0) & (y_true == 1)).sum())

    both_classes = 0 < y_true.sum() < len(y_true)
    return {
        "n": len(y_true),
        "positive_rate": float(y_true.mean()),
        "predicted_positive_rate": float(predicted.mean()),
        "accuracy": float((predicted == y_true).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted))
        if both_classes
        else None,
        "roc_auc": float(roc_auc_score(y_true, probability)) if both_classes else None,
        "log_loss": float(log_loss(y_true, np.clip(probability, 1e-7, 1 - 1e-7), labels=[0, 1])),
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
    }
