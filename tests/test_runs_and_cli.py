"""End-to-end: train a tiny model on synthetic data, then evaluate and predict."""

import json
from pathlib import Path

import pytest

from cryptocast.cli import main
from cryptocast.config import Config
from cryptocast.runs import evaluate_run, format_metrics, load_run, predict_latest, train


@pytest.fixture(scope="module")
def finished_run(tmp_path_factory) -> tuple[Path, dict]:
    """Train once and share the run between the tests of this module."""
    import numpy as np
    import pandas as pd

    from cryptocast.config import DataConfig, ModelConfig, SplitConfig, TaskConfig, TrainConfig
    from tests.conftest import START, random_walk

    data_dir = tmp_path_factory.mktemp("data")
    for seed, pair in enumerate(("AAA-USD", "BBB-USD"), start=1):
        closes = random_walk(3000, seed=seed)
        frame = pd.DataFrame(
            {
                "time": START + 60 * np.arange(len(closes)),
                "low": closes,
                "high": closes,
                "open": closes,
                "close": closes,
                "volume": np.ones(len(closes)),
            }
        )
        frame.to_csv(data_dir / f"{pair}.csv", header=False, index=False)

    config = Config(
        data=DataConfig(directory=data_dir, pairs=("AAA-USD", "BBB-USD"), target="AAA-USD"),
        task=TaskConfig(seq_len=10, horizon=3),
        split=SplitConfig(validation=0.2, test=0.2),
        model=ModelConfig(lstm_units=(4,), dense_units=4, dropout=0.0),
        train=TrainConfig(epochs=2, batch_size=64, patience=1, seed=7),
    )
    run_dir = tmp_path_factory.mktemp("runs") / "AAA-USD-3m"
    metrics = train(config, run_dir, verbose=0)
    return run_dir, metrics


def test_a_run_directory_is_self_contained(finished_run):
    run_dir, _ = finished_run

    assert {path.name for path in run_dir.iterdir()} == {
        "config.json",
        "scaler.json",
        "model.keras",
        "history.csv",
        "metrics.json",
    }
    config, scaler, model = load_run(run_dir)
    assert config.task.seq_len == 10
    assert len(scaler.columns) == 4
    assert model.input_shape == (None, 10, 4)


def test_metrics_cover_the_model_and_every_baseline(finished_run):
    _, metrics = finished_run

    for split in ("validation", "test"):
        assert set(metrics[split]) == {"lstm", "logistic_regression", "momentum", "majority"}
        for scores in metrics[split].values():
            assert 0.0 <= scores["accuracy"] <= 1.0
            assert scores["n"] == metrics["periods"][split]["windows"]
    assert metrics["test"]["majority"]["roc_auc"] == pytest.approx(0.5)


def test_majority_baseline_follows_the_real_class_mix_not_the_balanced_sample(finished_run):
    _, metrics = finished_run
    majority = metrics["test"]["majority"]
    up_is_more_common_in_training = metrics["periods"]["train"]["positive_rate"] >= 0.5

    # it predicts one class for every window: the one that was more common in training
    assert majority["predicted_positive_rate"] == (1.0 if up_is_more_common_in_training else 0.0)
    expected_accuracy = (
        majority["positive_rate"]
        if up_is_more_common_in_training
        else 1 - majority["positive_rate"]
    )
    assert majority["accuracy"] == pytest.approx(expected_accuracy)


def test_scores_are_also_broken_down_by_day(finished_run):
    _, metrics = finished_run

    by_day = metrics["test_by_day"]

    # the 600-minute test period of the synthetic market touches at most two calendar days
    assert 1 <= len(by_day) <= 2
    assert sum(row["windows"] for row in by_day) == metrics["periods"]["test"]["windows"]
    for row in by_day:
        assert set(row["roc_auc"]) == {"lstm", "logistic_regression", "momentum", "majority"}
        assert row["roc_auc"]["majority"] == pytest.approx(0.5)


def test_training_data_is_balanced_but_held_out_data_is_not(finished_run):
    _, metrics = finished_run

    assert metrics["training_windows_used"] <= metrics["periods"]["train"]["windows"]
    assert metrics["test"]["lstm"]["positive_rate"] == pytest.approx(
        metrics["periods"]["test"]["positive_rate"]
    )


def test_re_evaluating_a_saved_run_reproduces_its_metrics(finished_run):
    run_dir, metrics = finished_run

    again = evaluate_run(run_dir)

    assert again["test"]["lstm"]["roc_auc"] == pytest.approx(
        metrics["test"]["lstm"]["roc_auc"], abs=1e-6
    )
    assert again["test"]["logistic_regression"] == metrics["test"]["logistic_regression"]
    assert json.loads((run_dir / "metrics.json").read_text())["periods"] == again["periods"]


def test_prediction_uses_the_latest_complete_window(finished_run):
    run_dir, _ = finished_run

    prediction = predict_latest(run_dir)

    assert prediction["target"] == "AAA-USD"
    assert prediction["horizon_minutes"] == 3
    assert 0.0 <= prediction["probability_up"] <= 1.0
    # 3,000 one-minute bars starting at 2020-09-13 12:27 UTC end at 2020-09-15 14:26
    assert prediction["as_of"].startswith("2020-09-15T14:26")


def test_metrics_table_lists_every_model(finished_run):
    _, metrics = finished_run

    table = format_metrics(metrics, "test")

    assert "AAA-USD, direction after 3 min" in table
    for name in ("lstm", "logistic_regression", "momentum", "majority"):
        assert name in table


def test_loading_an_unfinished_run_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="not a finished run"):
        load_run(tmp_path)


def test_cli_data_summarises_pairs_and_splits(market_dir, tmp_path, capsys):
    config_path = tmp_path / "experiment.toml"
    config_path.write_text(
        f'[data]\ndirectory = "{market_dir.as_posix()}"\n'
        'pairs = ["AAA-USD", "BBB-USD"]\ntarget = "AAA-USD"\n\n'
        "[task]\nseq_len = 10\nhorizon = 3\n"
    )

    exit_code = main(["data", "--config", str(config_path)])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "AAA-USD" in output
    assert "BBB-USD" in output
    for split in ("train", "validation", "test"):
        assert split in output


def test_cli_train_evaluate_predict(market_dir, tmp_path, capsys):
    config_path = tmp_path / "experiment.toml"
    config_path.write_text(
        f'[data]\ndirectory = "{market_dir.as_posix()}"\n'
        'pairs = ["AAA-USD", "BBB-USD"]\ntarget = "AAA-USD"\n\n'
        "[task]\nseq_len = 10\nhorizon = 3\n\n"
        "[split]\nvalidation = 0.2\ntest = 0.2\n\n"
        "[model]\nlstm_units = [4]\ndense_units = 4\ndropout = 0.0\n\n"
        "[train]\nepochs = 5\npatience = 1\n"
    )
    run_dir = tmp_path / "run"

    assert (
        main(
            [
                "train",
                "--config",
                str(config_path),
                "--epochs",
                "1",
                "--run-dir",
                str(run_dir),
                "--quiet",
            ]
        )
        == 0
    )
    assert "roc_auc" in capsys.readouterr().out
    assert json.loads((run_dir / "config.json").read_text())["train"]["epochs"] == 1

    assert main(["evaluate", str(run_dir)]) == 0
    assert "validation:" in capsys.readouterr().out

    assert main(["predict", str(run_dir)]) == 0
    assert "probability_up" in json.loads(capsys.readouterr().out)


def test_cli_reports_problems_without_a_traceback(tmp_path, capsys):
    exit_code = main(["evaluate", str(tmp_path / "missing")])

    assert exit_code == 1
    assert "error:" in capsys.readouterr().err


def test_cli_target_override_is_validated(market_dir, tmp_path, capsys):
    config_path = tmp_path / "experiment.toml"
    config_path.write_text(
        f'[data]\ndirectory = "{market_dir.as_posix()}"\n'
        'pairs = ["AAA-USD", "BBB-USD"]\ntarget = "AAA-USD"\n'
    )

    exit_code = main(["data", "--config", str(config_path), "--target", "DOGE-USD"])

    assert exit_code == 1
    assert "DOGE-USD" in capsys.readouterr().err
