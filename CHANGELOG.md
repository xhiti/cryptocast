# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.0] - 2026-11-28

A rewrite of the 2021 script as an installable, tested package. The question it asks is the same;
the way the answer is measured is not.

### Changed

- **Name.** The project and its Python package are now called `cryptocast`.
- **Structure.** One 150-line script became a package under `src/cryptocast` with separate modules
  for data, features, windows, model, baselines, metrics and runs, plus a command-line interface.
- **Data handling.** Bars are placed on a regular one-minute timeline. Short gaps are filled as
  "no trade"; outages are excluded instead of being silently spanned by a window.
- **Features.** Log returns and log volume replace percentage changes.
- **Evaluation.** Separate validation and test periods, scaling statistics from the training period
  only, a purge between periods, and held-out data kept at its natural class mix.
- **Model code.** Keras 3 `LSTM` layers replace the removed `CuDNNLSTM`; the output is a single
  probability. The architecture (three LSTM layers of 128 units, dropout, batch normalisation, a
  dense layer of 32) is unchanged.
- **Layout.** Data moved to `data/raw/`, the report to `docs/report/`.

### Added

- Baselines scored on the same windows: majority class, momentum and logistic regression.
- ROC AUC and balanced accuracy next to accuracy, for the whole test period and per day.
- `cryptocast data | train | evaluate | predict` commands and TOML configuration.
- Self-contained run directories: configuration, scaler, model, training history and metrics.
- 88 tests, including one that fails if any preprocessing step leaks future prices.
- Lint and test workflow on GitHub Actions for Python 3.11 and 3.13.
- Methodology, measured results for all four pairs, model card and data notes; MIT licence for the
  code.

### Fixed

- Only the last-loaded pair's columns were normalised, because the loop read a leftover global
  variable; the other six inputs reached the network as raw prices and volumes.
- Validation data was scaled with its own statistics and balanced to 50/50.
- The same hold-out data was used to monitor training and to report the final score.
- Training was not reproducible: no seed was set.
- The script did not run on current TensorFlow and pandas (`CuDNNLSTM`, positional `drop` axis,
  deprecated optimizer arguments, a checkpoint callback whose arguments were passed to
  `str.format`).

### Removed

- Trained model files and TensorBoard logs from the repository. A run is now reproduced with
  `cryptocast train`; outputs go to the ignored `runs/` directory.
- Placeholder files (`venv/venv`, `logs/Log`, `models/model`).

## [1.0.0] - 2021-07-01

The coursework as submitted for the Artificial Intelligence course of the MSc in Informatics,
University of Tirana: `crypto.py`, the four data files, two trained models, TensorBoard logs and the
project report.

[2.0.0]: https://github.com/xhiti/cryptocast/compare/v1.0.0...v2.0.0
[1.0.0]: https://github.com/xhiti/cryptocast/tree/v1.0.0
