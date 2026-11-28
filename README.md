# cryptocast

[![CI](https://github.com/xhiti/cryptocast/actions/workflows/ci.yml/badge.svg)](https://github.com/xhiti/cryptocast/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776AB)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Will the price be higher three minutes from now? **cryptocast** trains an LSTM on one-minute bars of
four cryptocurrency pairs to answer that, and then does the part that projects of this kind usually
skip: it scores the answer against simple baselines, on a period the model has never seen.

> **Background.** This started in 2021 as coursework for the Artificial Intelligence course of an MSc
> in Informatics at the University of Tirana. It followed the cryptocurrency case study of the
> [*Deep Learning basics with Python, TensorFlow and Keras*](https://pythonprogramming.net/cryptocurrency-recurrent-neural-network-deep-learning-python-tensorflow-keras)
> series on pythonprogramming.net and uses the dataset published with it. In 2026 the single script
> was rewritten as a tested package with a leak-free evaluation. The 2021 version is preserved as tag
> [`v1.0.0`](https://github.com/xhiti/cryptocast/tree/v1.0.0), its
> [report](docs/report/cryptocurrency-prediction-report-2021.pdf) is in `docs/report`, and
> [`CHANGELOG.md`](CHANGELOG.md) lists what changed and why.

## Results

ROC AUC on the held-out test period (2018-08-14 to 2018-08-25, about 14,900 predictions per target).
0.5 is chance.

| Target | LSTM | Logistic regression | Momentum rule | Always "not up" |
| --- | ---: | ---: | ---: | ---: |
| BTC-USD | **0.569** | 0.554 | 0.515 | 0.500 |
| ETH-USD | **0.574** | 0.535 | 0.517 | 0.500 |
| LTC-USD | **0.582** | 0.576 | 0.522 | 0.500 |
| BCH-USD | **0.611** | 0.589 | 0.524 | 0.500 |

What that means in plain terms:

- **There is a signal, and it is small.** The network is above chance for every target on every one
  of the 12 test days, but it ranks an "up" minute above a "not up" minute only 57 to 61 times in 100.
- **Most of it is linear.** A logistic regression on the same window gets most of the way there. The
  LSTM's extra edge is consistent for ETH and BCH and within the noise for BTC and LTC.
- **Bigger is not better.** A network a sixth of the size scores the same on BTC (0.577) in two and
  a half minutes instead of twenty-two.
- **It is not a trading strategy.** No fees, spread or slippage are modelled, the data is ten weeks
  of 2018, and part of the edge may be an artefact of thinly traded pairs.

The full tables, the per-day breakdown and the reasoning are in [docs/results.md](docs/results.md).

## How it works

```mermaid
flowchart LR
    A[Minute bars<br/>BTC, ETH, LTC, BCH] --> B[Regular timeline<br/>outages excluded]
    B --> C[Log returns and<br/>log volume]
    C --> D[Split by time<br/>70 / 15 / 15]
    D --> E[Scale with training<br/>statistics only]
    E --> F[60-minute windows]
    F --> G[LSTM<br/>3 x 128]
    F --> H[Baselines]
    G --> I[Test-period scores]
    H --> I
```

1. **Timeline.** A minute in which nothing traded has no row in the raw files. The loader rebuilds a
   regular one-minute grid, fills short gaps as "price unchanged, volume zero" and keeps outages out.
2. **Features.** Log return and log volume for each of the four pairs: eight numbers per minute.
3. **Label.** 1 if the target closes strictly higher `horizon` minutes later, otherwise 0.
4. **Split.** By time, never shuffled: 70 % training, 15 % validation, 15 % test, with the rows whose
   labels would reach into the next period removed.
5. **Model.** Three LSTM layers of 128 units, then a dense layer and one sigmoid output. Training
   stops when the validation AUC stops improving.
6. **Evaluation.** The network and three baselines are scored on the same test windows.

Each step and the reasoning behind it is in [docs/methodology.md](docs/methodology.md).

## Quick start

Requires Python 3.11 or later. The data is in the repository, so there is nothing to download.

```bash
git clone https://github.com/xhiti/cryptocast.git
cd cryptocast
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e .

cryptocast data                                      # what is in the data, and how it is split
cryptocast train --config configs/fast.toml          # small network, a few minutes on a laptop CPU
cryptocast train --config configs/default.toml       # the reference model, about 20 minutes on CPU
```

`train` prints the test scores of the network and the baselines and writes everything needed to
reproduce or reuse the run to `runs/<target>-<horizon>m/`:

```text
runs/BTC-USD-3m/
  config.json    the exact configuration
  scaler.json    feature statistics from the training period
  model.keras    the network at its best validation epoch
  history.csv    loss and metrics per epoch
  metrics.json   validation and test scores, model and baselines
```

## Commands

| Command | What it does |
| --- | --- |
| `cryptocast data` | Summarise each pair (bars, gaps) and the train, validation and test periods |
| `cryptocast train` | Train, keep the best validation epoch, score against the baselines |
| `cryptocast evaluate RUN_DIR` | Re-score a finished run from its saved model and scaler |
| `cryptocast predict RUN_DIR` | Estimate the direction after the latest complete window in the data |

`data` and `train` accept `--config FILE` and `--target PAIR`; `train` also accepts `--epochs N` and
`--run-dir DIR`. Run any command with `--help` for details.

## Configuration

An experiment is one TOML file. Every key is optional and defaults to the reference experiment:

```toml
[data]
pairs = ["BTC-USD", "ETH-USD", "LTC-USD", "BCH-USD"]   # all of them feed the model
target = "BTC-USD"                                     # the one being predicted
max_gap_minutes = 5

[task]
seq_len = 60        # minutes of history per window
horizon = 3         # minutes ahead

[model]
lstm_units = [128, 128, 128]

[train]
epochs = 10
batch_size = 64
patience = 3
balance = "undersample"
seed = 42
```

The full file with comments is [`configs/default.toml`](configs/default.toml). Values are validated
when the file is loaded, so a typo fails immediately instead of an hour into training.

## Project layout

```text
src/cryptocast/
  config.py      typed, validated configuration
  data.py        reading bars, regular timeline, gap handling
  features.py    returns, volume, labels, scaler
  windows.py     chronological split, windows, class balancing
  dataset.py     the steps above assembled into train / validation / test
  model.py       the LSTM
  baselines.py   majority, momentum, logistic regression
  metrics.py     ROC AUC, balanced accuracy, accuracy, confusion counts
  runs.py        train, evaluate, predict; run directories
  cli.py         the cryptocast command
tests/           88 tests on synthetic data
configs/         default and fast experiments
data/raw/        the four files of minute bars, with notes
docs/            methodology, results, reference runs, model card, the 2021 report
```

## Why the numbers can be trusted

Forecasting results are easy to inflate by accident. These are the ways this project guards against
it:

- **Time-ordered split.** Neighbouring windows share 59 of their 60 rows, so a shuffled split would
  test the model on near-copies of its training data.
- **Purged boundaries.** A label looks three minutes ahead; the rows at the end of each period that
  would be labelled with the next period's prices are dropped.
- **Training-only scaling.** Means and standard deviations come from the training period and are
  reused unchanged everywhere else.
- **Untouched test period.** It affects neither the weights, nor the scaling, nor the stopping
  epoch. Only training data is class-balanced.
- **Baselines.** A score means little until it is compared with what a trivial rule achieves.
- **A leak detector in the test suite.** The whole pipeline is run on random walks, where nothing is
  predictable. If any step let the future reach the inputs, the measured AUC would leave 0.5 and the
  test would fail.

## Development

```bash
pip install -e ".[dev]"
make lint      # ruff check and format check
make test      # pytest with coverage
```

Every push and pull request runs the linter and the test suite on Python 3.11 and 3.13, and loads
and splits the real data, on [GitHub Actions](.github/workflows/ci.yml).

## Documentation

- [Methodology](docs/methodology.md): every step from raw bars to scores, and what changed from 2021
- [Results](docs/results.md): full tables for all four targets, training curves, how to reproduce
- [Model card](docs/model-card.md): intended use and limitations
- [Data notes](data/README.md): format, gaps, origin
- Video walkthrough of the 2021 version, in four parts:
  [introduction](https://www.youtube.com/watch?v=oESlmdlhCUo&list=PLIyMdo23wpZ9-kJmmLyPAJdawl8ClpaaO),
  [normalising and creating sequences](https://www.youtube.com/watch?v=8KTxYyVCyuo&list=PLIyMdo23wpZ9-kJmmLyPAJdawl8ClpaaO&index=2),
  [balancing sequence data](https://www.youtube.com/watch?v=Ll-XcbHr75A&list=PLIyMdo23wpZ9-kJmmLyPAJdawl8ClpaaO&index=3),
  [building and testing the model](https://www.youtube.com/watch?v=RPCBrO5HpKU&list=PLIyMdo23wpZ9-kJmmLyPAJdawl8ClpaaO&index=4)

## Disclaimer

This is a study of a modelling technique, not a trading system and not financial advice. The edge
measured here is small, comes from ten weeks of 2018 data, and ignores fees, spreads and slippage.

## License

The code is released under the [MIT License](LICENSE). The data files are not covered by it; see the
[data notes](data/README.md#origin-and-licence).
