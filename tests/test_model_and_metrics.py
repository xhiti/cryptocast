import numpy as np
import pytest

from cryptocast.config import ModelConfig
from cryptocast.metrics import classification_metrics
from cryptocast.model import build_model


def test_model_maps_a_window_to_one_probability():
    model = build_model(seq_len=12, n_features=6, config=ModelConfig(lstm_units=(8, 4)))

    output = model.predict(np.zeros((5, 12, 6), dtype="float32"), verbose=0)

    assert output.shape == (5, 1)
    assert ((output >= 0) & (output <= 1)).all()


def test_model_has_one_lstm_layer_per_configured_size():
    model = build_model(seq_len=12, n_features=6, config=ModelConfig(lstm_units=(8, 4, 2)))

    lstm_layers = [layer for layer in model.layers if layer.name.startswith("lstm_")]

    assert [layer.units for layer in lstm_layers] == [8, 4, 2]
    assert [layer.return_sequences for layer in lstm_layers] == [True, True, False]


def test_perfect_predictions_score_perfectly():
    metrics = classification_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))

    assert metrics["accuracy"] == 1.0
    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert (metrics["true_positive"], metrics["true_negative"]) == (2, 2)
    assert (metrics["false_positive"], metrics["false_negative"]) == (0, 0)


def test_a_constant_prediction_earns_the_class_share_but_no_skill():
    y_true = np.array([0] * 70 + [1] * 30)

    metrics = classification_metrics(y_true, np.full(100, 0.3))

    assert metrics["accuracy"] == pytest.approx(0.70)  # looks good ...
    assert metrics["balanced_accuracy"] == pytest.approx(0.5)  # ... but is chance
    assert metrics["roc_auc"] == pytest.approx(0.5)
    assert metrics["positive_rate"] == pytest.approx(0.30)
    assert metrics["predicted_positive_rate"] == 0.0


def test_confusion_counts():
    metrics = classification_metrics(np.array([1, 1, 1, 0, 0]), np.array([0.9, 0.6, 0.2, 0.7, 0.1]))

    assert metrics["true_positive"] == 2
    assert metrics["false_negative"] == 1
    assert metrics["false_positive"] == 1
    assert metrics["true_negative"] == 1
    assert metrics["n"] == 5


def test_auc_is_undefined_with_a_single_class():
    metrics = classification_metrics(np.array([1, 1, 1]), np.array([0.9, 0.8, 0.7]))

    assert metrics["roc_auc"] is None
    assert metrics["balanced_accuracy"] is None
    assert metrics["accuracy"] == 1.0
