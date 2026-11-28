from pathlib import Path

import pytest

from cryptocast.config import Config, DataConfig, ModelConfig, SplitConfig, TaskConfig, TrainConfig


def test_defaults_describe_the_original_experiment():
    config = Config()

    assert config.data.pairs == ("BTC-USD", "ETH-USD", "LTC-USD", "BCH-USD")
    assert config.task.seq_len == 60
    assert config.task.horizon == 3
    assert config.model.lstm_units == (128, 128, 128)
    assert config.train.batch_size == 64


def test_toml_overrides_only_what_it_names(tmp_path: Path):
    path = tmp_path / "experiment.toml"
    path.write_text(
        '[data]\ndirectory = "somewhere"\ntarget = "ETH-USD"\n\n'
        "[model]\nlstm_units = [16, 8]\n\n"
        "[train]\nepochs = 2\n"
    )

    config = Config.from_toml(path)

    assert config.data.directory == Path("somewhere")
    assert config.data.target == "ETH-USD"
    assert config.model.lstm_units == (16, 8)
    assert config.train.epochs == 2
    assert config.task == TaskConfig()  # untouched section keeps its defaults


def test_round_trip_through_plain_data():
    config = Config(task=TaskConfig(seq_len=30, horizon=5), train=TrainConfig(balance="none"))

    assert Config.from_dict(config.to_dict()) == config


@pytest.mark.parametrize(
    "raw",
    [
        {"optimiser": {}},
        {"train": {"epoch": 3}},
    ],
)
def test_unknown_sections_and_keys_are_rejected(raw: dict):
    with pytest.raises(ValueError, match="unknown"):
        Config.from_dict(raw)


@pytest.mark.parametrize(
    "build",
    [
        lambda: DataConfig(pairs=()),
        lambda: DataConfig(pairs=("BTC-USD", "BTC-USD")),
        lambda: DataConfig(target="DOGE-USD"),
        lambda: DataConfig(max_gap_minutes=-1),
        lambda: TaskConfig(seq_len=0),
        lambda: TaskConfig(horizon=0),
        lambda: SplitConfig(validation=0.0),
        lambda: SplitConfig(validation=0.6, test=0.4),
        lambda: ModelConfig(lstm_units=()),
        lambda: ModelConfig(dropout=1.0),
        lambda: TrainConfig(epochs=0),
        lambda: TrainConfig(learning_rate=0.0),
        lambda: TrainConfig(balance="oversample"),
    ],
)
def test_invalid_values_fail_at_construction(build):
    with pytest.raises(ValueError, match=r"\w+\.\w+"):
        build()
