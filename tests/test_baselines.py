import numpy as np

from cryptocast.baselines import majority_probability, momentum_probability
from cryptocast.config import Config
from cryptocast.dataset import build_dataset


def test_majority_predicts_the_training_share_everywhere():
    probability = majority_probability(np.array([1, 0, 0, 0]), n=3)

    assert list(probability) == [0.25, 0.25, 0.25]


def test_momentum_is_above_one_half_exactly_when_the_price_rose(small_config: Config):
    dataset = build_dataset(small_config)
    ends = dataset.ends["test"]
    horizon = small_config.task.horizon

    probability = momentum_probability(dataset, ends, horizon)

    rose = dataset.target_close[ends] > dataset.target_close[ends - horizon]
    fell = dataset.target_close[ends] < dataset.target_close[ends - horizon]
    assert (probability[rose] > 0.5).all()
    assert (probability[fell] < 0.5).all()
    assert ((probability > 0) & (probability < 1)).all()
