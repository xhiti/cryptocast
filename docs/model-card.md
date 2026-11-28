# Model card

## Summary

| | |
| --- | --- |
| Model | Stacked LSTM binary classifier (3 x 128 units, dense 32, sigmoid output), about 339,000 parameters |
| Task | Estimate the probability that a cryptocurrency pair closes higher `horizon` minutes ahead |
| Input | The last 60 minutes of log return and log volume for BTC-USD, ETH-USD, LTC-USD and BCH-USD (60 x 8 values) |
| Output | One number between 0 and 1: the estimated probability of "up" |
| Framework | Keras 3 on TensorFlow |
| Reference configuration | [`configs/default.toml`](../configs/default.toml) |

## Intended use

- Studying how a recurrent network is trained and, above all, evaluated on a financial time series.
- A worked example of leak-free preprocessing: time-ordered splits, purging, training-only scaling.
- A baseline to compare other sequence models against on the same data and protocol.

## Not intended for

- **Trading or any financial decision.** See the limitations below; the measured edge is small, the
  evaluation ignores every cost of trading, and the data is a ten-week sample from 2018.
- Any market, period or bar size other than the one it was trained on, without retraining and
  re-evaluating.

## Training data

One-minute bars for four pairs from 2018-06-14 to 2018-08-25, described in the
[data notes](../data/README.md). The first 70 % of the timeline is used for training, the next 15 %
for choosing the stopping epoch, the last 15 % for the reported scores.

## Evaluation

Scores on the held-out test period, next to three baselines, are in [results.md](results.md). The
procedure is described in [methodology.md](methodology.md).

## Limitations

- **Small and old sample.** Ten weeks from a single market regime. There is no evidence about how
  the model behaves in any other period.
- **One test period.** The scores come from a single stretch of about eleven days. They have not
  been confirmed by walk-forward evaluation over several periods, so part of any difference between
  models may be luck.
- **Direction only.** The label says whether the price rose, not by how much. A model can be right
  more often than not and still lose money if its errors fall on the large moves.
- **No trading costs.** Fees, the bid-ask spread and slippage are not modelled. At a three-minute
  horizon they are large relative to the typical price move.
- **"Not up" mixes two cases.** An unchanged price and a fall share a class.
- **Last-trade prices.** The model sees the last trade of each minute, not the order book. A price
  that "rose" may only have moved from the bid to the ask, and in a thinly traded pair the last
  trade can be stale. The results suggest that part of the measured edge comes from exactly this.
- **Uncalibrated threshold.** Training data is class-balanced, so the output is not a calibrated
  probability and 0.5 is not a sensible decision threshold on real data. The scores are meaningful
  as a ranking.
- **Input coupling.** All four pairs are inputs, so an outage in one pair removes those minutes for
  every target.

## Reproducing

```bash
pip install -e .
cryptocast train --config configs/default.toml --target BTC-USD
cryptocast evaluate runs/BTC-USD-3m
```

Training is seeded, but results can differ in the last decimals between machines and library
versions.
