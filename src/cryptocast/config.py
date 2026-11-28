"""Experiment configuration: typed, validated and loadable from TOML.

Every knob of an experiment lives here, so a run can be reproduced from its
saved configuration alone. Invalid values fail at construction time, not an
hour into training.
"""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Self

BALANCE_MODES = ("undersample", "none")


@dataclass(frozen=True)
class DataConfig:
    """Where the minute bars live and which pairs to use."""

    directory: Path = Path("data/raw")
    pairs: tuple[str, ...] = ("BTC-USD", "ETH-USD", "LTC-USD", "BCH-USD")
    target: str = "BTC-USD"
    max_gap_minutes: int = 5

    def __post_init__(self) -> None:
        if not self.pairs:
            raise ValueError("data.pairs must name at least one pair")
        if len(set(self.pairs)) != len(self.pairs):
            raise ValueError("data.pairs contains duplicates")
        if self.target not in self.pairs:
            raise ValueError(f"data.target {self.target!r} is not one of data.pairs")
        if self.max_gap_minutes < 0:
            raise ValueError("data.max_gap_minutes must not be negative")


@dataclass(frozen=True)
class TaskConfig:
    """What is predicted: the direction of the target `horizon` minutes ahead."""

    seq_len: int = 60
    horizon: int = 3

    def __post_init__(self) -> None:
        if self.seq_len < 1:
            raise ValueError("task.seq_len must be at least 1")
        if self.horizon < 1:
            raise ValueError("task.horizon must be at least 1")


@dataclass(frozen=True)
class SplitConfig:
    """Share of the timeline held out, taken from the end in time order."""

    validation: float = 0.15
    test: float = 0.15

    def __post_init__(self) -> None:
        if not 0 < self.validation < 1 or not 0 < self.test < 1:
            raise ValueError("split.validation and split.test must lie strictly between 0 and 1")
        if self.validation + self.test >= 1:
            raise ValueError("split.validation + split.test must leave room for training data")


@dataclass(frozen=True)
class ModelConfig:
    """Stacked LSTM followed by one dense layer."""

    lstm_units: tuple[int, ...] = (128, 128, 128)
    dense_units: int = 32
    dropout: float = 0.2

    def __post_init__(self) -> None:
        if not self.lstm_units or any(units < 1 for units in self.lstm_units):
            raise ValueError("model.lstm_units must list at least one positive layer size")
        if self.dense_units < 1:
            raise ValueError("model.dense_units must be at least 1")
        if not 0 <= self.dropout < 1:
            raise ValueError("model.dropout must lie in [0, 1)")


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation settings."""

    epochs: int = 10
    batch_size: int = 64
    learning_rate: float = 1e-3
    patience: int = 3
    balance: str = "undersample"
    seed: int = 42

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError("train.epochs must be at least 1")
        if self.batch_size < 1:
            raise ValueError("train.batch_size must be at least 1")
        if self.learning_rate <= 0:
            raise ValueError("train.learning_rate must be positive")
        if self.patience < 0:
            raise ValueError("train.patience must not be negative")
        if self.balance not in BALANCE_MODES:
            raise ValueError(f"train.balance must be one of {BALANCE_MODES}")


@dataclass(frozen=True)
class Config:
    """A complete experiment."""

    data: DataConfig = field(default_factory=DataConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Self:
        """Build a configuration from nested dictionaries, rejecting unknown keys."""
        unknown = set(raw) - set(_SECTIONS)
        if unknown:
            raise ValueError(f"unknown configuration section(s): {sorted(unknown)}")
        return cls(
            **{
                name: _build_section(section_type, name, raw.get(name, {}))
                for name, section_type in _SECTIONS.items()
            }
        )

    @classmethod
    def from_toml(cls, path: str | Path) -> Self:
        """Load a configuration file. Missing keys keep their defaults."""
        with Path(path).open("rb") as handle:
            return cls.from_dict(tomllib.load(handle))

    def to_dict(self) -> dict[str, Any]:
        """Return plain, JSON-serialisable data that `from_dict` accepts back."""
        return _plain(asdict(self))


_SECTIONS: dict[str, type] = {
    "data": DataConfig,
    "task": TaskConfig,
    "split": SplitConfig,
    "model": ModelConfig,
    "train": TrainConfig,
}


def _build_section(section_type: type, name: str, values: dict[str, Any]) -> Any:
    known = {item.name for item in fields(section_type)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown key(s) in [{name}]: {sorted(unknown)}")

    converted: dict[str, Any] = {}
    for key, value in values.items():
        if isinstance(value, list):
            converted[key] = tuple(value)
        elif key == "directory":
            converted[key] = Path(value)
        else:
            converted[key] = value
    return section_type(**converted)


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_plain(item) for item in value]
    if isinstance(value, Path):
        return value.as_posix()
    return value
