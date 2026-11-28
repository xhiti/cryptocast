# Results

Four models were trained with the reference configuration
([`configs/default.toml`](../configs/default.toml)), one per target pair. Each predicts whether its
target closes higher three minutes later, from the last 60 minutes of all four pairs.

Everything below is measured on the **test period**, 2018-08-14 21:24 to 2018-08-25 16:37 UTC, which
played no part in training, scaling or choosing the stopping epoch. The raw numbers are in
[`reference-runs/`](reference-runs): `metrics.json`, `history.csv` and `config.json` for every run.

## Headline: ROC AUC on the test period

0.5 is chance. Higher is better.

| Target | LSTM | Logistic regression | Momentum | Majority |
| --- | ---: | ---: | ---: | ---: |
| BTC-USD | **0.569** | 0.554 | 0.515 | 0.500 |
| ETH-USD | **0.574** | 0.535 | 0.517 | 0.500 |
| LTC-USD | **0.582** | 0.576 | 0.522 | 0.500 |
| BCH-USD | **0.611** | 0.589 | 0.524 | 0.500 |

## What this says

1. **There is a signal, and it is small.** Every model that looks at the 60-minute window scores
   above chance for every target, but an AUC of 0.57 to 0.61 means the model ranks an "up" minute
   above a "not up" minute only 57 to 61 times in 100.
2. **Most of it is linear.** Logistic regression on the flattened window captures the bulk of the
   edge. The LSTM adds between 0.006 and 0.039 AUC on top.
3. **"The last move continues" is not the signal.** The momentum rule is within 0.025 of chance on
   the test period and falls below 0.5 for three of the four targets on the validation period.
4. **A much smaller network does just as well.** For BTC-USD, two LSTM layers of 64 units
   ([`configs/fast.toml`](../configs/fast.toml), a sixth of the parameters) reach a test AUC of 0.577
   against 0.569 for the reference model, in about two and a half minutes instead of twenty-two.
   From one run each, that is a tie, not a win, but it shows the size of the reference network is
   not what produces the result.

## How steady is it?

One number for eleven days can hide a model that is right on a few days and useless on the rest. The
test period touches 12 calendar days (the first and last are partial). Per day:

| Target | Days LSTM above 0.5 | Days LSTM above logistic regression | LSTM daily AUC, min to max |
| --- | ---: | ---: | --- |
| BTC-USD | 12 of 12 | 8 of 12 | 0.528 to 0.600 |
| ETH-USD | 12 of 12 | 11 of 12 | 0.515 to 0.620 |
| LTC-USD | 12 of 12 | 8 of 12 | 0.555 to 0.615 |
| BCH-USD | 12 of 12 | 12 of 12 | 0.582 to 0.669 |

The edge over chance is present on every day. The LSTM's edge over the linear model is consistent
for ETH-USD and BCH-USD; for BTC-USD and LTC-USD the two are hard to tell apart.

The validation period, which precedes the test period, gives the same picture, so the test scores
are not a lucky stretch relative to the period the stopping epoch was chosen on:

| Target | LSTM, validation | LSTM, test | Logistic regression, validation | Logistic regression, test |
| --- | ---: | ---: | ---: | ---: |
| BTC-USD | 0.574 | 0.569 | 0.552 | 0.554 |
| ETH-USD | 0.566 | 0.574 | 0.547 | 0.535 |
| LTC-USD | 0.575 | 0.582 | 0.553 | 0.576 |
| BCH-USD | 0.601 | 0.611 | 0.585 | 0.589 |

## Accuracy, and why it is not the headline

| Target | Share of "up" | Majority | LSTM | Logistic regression | LSTM balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| BTC-USD | 47.1 % | 0.529 | 0.540 | 0.539 | 0.547 |
| ETH-USD | 46.6 % | 0.534 | 0.508 | 0.515 | 0.533 |
| LTC-USD | 43.7 % | 0.563 | 0.550 | 0.556 | 0.560 |
| BCH-USD | 43.0 % | 0.570 | 0.574 | 0.573 | 0.581 |

"Not up" is the larger class, so always answering "not up" already scores 53 to 57 %. On plain
accuracy the LSTM beats that only for BTC-USD and, barely, BCH-USD.

That is not a contradiction of the AUC table. The network is trained on class-balanced data, so its
0.5 threshold assumes "up" and "not up" are equally likely, which they are not; for ETH-USD it
answers "up" for 86 % of the test minutes. AUC measures whether the scores are *ordered* correctly
and is unaffected by where the threshold sits. Anyone who needed decisions rather than a ranking
would have to choose the threshold on the validation period first.

## A pattern worth being suspicious of

Predictability rises as trading gets thinner:

| Target | Minutes without a trade, outside outages | LSTM test AUC |
| --- | ---: | ---: |
| BTC-USD | 106 | 0.569 |
| ETH-USD | 350 | 0.574 |
| LTC-USD | 1,299 | 0.582 |
| BCH-USD | 10,958 | 0.611 |

This is an observation from four data points, not a finding. But it fits a mundane explanation better
than a profitable one: the "price" in this data is the last trade of the minute, and in a thinly
traded pair that price goes stale. When the busier pairs have just moved, the next trade in the quiet
pair is likely to follow. A model can learn that, yet nobody can buy at a stale last-trade price. A
part of the measured edge may therefore be an artefact of how the price is recorded. Testing this
would need quote data (bid and ask), which this dataset does not have.

## Training details

| Target | Training windows | Used after balancing | Validation windows | Test windows | Epochs | Best epoch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BTC-USD | 71,101 | 63,210 | 9,808 | 14,880 | 10 | 7 |
| ETH-USD | 71,102 | 63,512 | 9,811 | 14,880 | 10 | 7 |
| LTC-USD | 71,101 | 59,054 | 9,811 | 14,880 | 10 | 9 |
| BCH-USD | 71,090 | 60,968 | 9,800 | 14,868 | 10 | 9 |

- No run stopped early; all ten epochs ran and the weights of the best validation epoch were kept.
- The validation AUC moves by 0.01 to 0.02 from one epoch to the next (see each `history.csv`). Gaps
  between models of that size, such as the LSTM's lead over logistic regression for LTC-USD, are
  inside the noise.
- The validation period has fewer windows than the test period although both cover 15 % of the
  timeline, because the 3.7-day Bitcoin outage falls inside it.
- Environment: Python 3.12, TensorFlow 2.21.0, Keras 3.15.1, NumPy 2.5.5, pandas 3.1.1,
  scikit-learn 1.9.1, two CPU cores, no GPU. About 22 minutes per reference run.

## What these results do not show

- **That the model makes money.** Nothing here accounts for fees, the bid-ask spread or slippage,
  and at three minutes those are large compared with the typical move.
- **That the edge persists.** The data is ten weeks of 2018 and the test period is eleven days.
  A proper check would re-train and test over many successive periods (walk-forward evaluation).
- **Statistical significance of the small gaps.** Each configuration was trained once, with one seed.

See the [model card](model-card.md) for the full list of limitations.

## Reproducing

```bash
pip install -e .
for target in BTC-USD ETH-USD LTC-USD BCH-USD; do
    cryptocast train --config configs/default.toml --target "$target"
done
cryptocast train --config configs/fast.toml --run-dir runs/BTC-USD-3m-fast
```

Training is seeded. On a different machine or library version the last decimals can differ.
