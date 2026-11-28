"""The neural network: stacked LSTM layers followed by a small dense head."""

from __future__ import annotations

import keras
from keras import layers

from cryptocast.config import ModelConfig


def build_model(
    seq_len: int, n_features: int, config: ModelConfig, learning_rate: float = 1e-3
) -> keras.Model:
    """Build and compile the classifier.

    Input: ``[batch, seq_len, n_features]``. Output: one sigmoid unit, the
    estimated probability that the target closes higher at the horizon.

    Each LSTM layer is followed by dropout and batch normalisation, as in the
    2021 version of this project. The plain `LSTM` layer picks the cuDNN kernel
    by itself when a GPU is available, so no GPU-only layer class is needed.
    """
    inputs = keras.Input(shape=(seq_len, n_features), name="window")
    x = inputs
    last = len(config.lstm_units) - 1
    for position, units in enumerate(config.lstm_units):
        x = layers.LSTM(units, return_sequences=position < last, name=f"lstm_{position + 1}")(x)
        x = layers.Dropout(config.dropout)(x)
        x = layers.BatchNormalization()(x)

    x = layers.Dense(config.dense_units, activation="relu", name="dense")(x)
    x = layers.Dropout(config.dropout)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="probability_up")(x)

    model = keras.Model(inputs, outputs, name="cryptocast_lstm")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.AUC(name="auc"),
        ],
    )
    return model
