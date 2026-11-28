# Methodology

The question is deliberately narrow: **given the last 60 minutes of four cryptocurrency pairs, will
the target pair close higher three minutes from now?** It is a yes/no question asked once per minute.

This document walks through how the data becomes an answer, and why each step is done the way it is.
Most of the choices exist to prevent one thing: a model that looks good only because the evaluation
was unfair to reality.

```mermaid
flowchart LR
    A[Raw minute bars<br/>4 pairs] --> B[One regular<br/>timeline]
    B --> C[Features<br/>and labels]
    C --> D[Split by time<br/>train / validation / test]
    D --> E[Scale with<br/>training statistics]
    E --> F[60-minute<br/>windows]
    F --> G[LSTM]
    F --> H[Baselines]
    G --> I[Scores on the<br/>test period]
    H --> I
```

## 1. One regular timeline

The raw files contain a row only for minutes in which a trade happened
([data notes](../data/README.md)). Each pair is therefore placed on a gap-free one-minute grid
covering the period that all pairs share:

- a minute with no bar gets **volume 0** and the **previous close**, because that is what "nothing
  traded" means;
- the previous close is carried over at most `max_gap_minutes` (default 5). A longer gap is an
  outage, not a quiet market, so prices there stay unknown.

Rows with an unknown price are never deleted. They stay in the timeline as missing values, which is
what later stops a window from silently jumping across an outage.

## 2. Features

For each of the four pairs, per minute:

| Feature | Definition | Why |
| --- | --- | --- |
| Return | `log(close[t] / close[t-1])` | Prices of different coins differ by orders of magnitude and drift over time; returns are comparable and stable. Log returns add up over time and treat rises and falls symmetrically. |
| Volume | `log(1 + volume[t])` | Volume has a very heavy right tail. The logarithm compresses it, and `1 +` keeps the zero-volume minutes defined. |

That gives 8 inputs per minute. A feature uses information up to its own minute and nothing later.

## 3. Label

`1` if the target's close at `t + horizon` is **strictly higher** than at `t`, otherwise `0`.

"Otherwise" includes an unchanged price, which is common at this time scale: for BTC-USD at three
minutes, roughly one minute in six. The two classes are therefore "up" and "not up", and they are not
equally frequent. The label is undefined where either price is unknown.

## 4. Split by time

The timeline is cut once, in order: the first 70 % for training, the next 15 % for validation, the
last 15 % for testing.

Shuffling before splitting would be a serious mistake here. Two windows one minute apart share 59 of
their 60 rows, so a random split puts near-copies of every test window into the training set, and the
model is then graded on examples it has effectively seen.

Two further details close smaller leaks:

- **Purge.** The label of minute *t* depends on the price at *t + horizon*. The last `horizon`
  minutes of the training period would be labelled with validation prices, so they are dropped. The
  same is done at the end of validation.
- **No shared rows.** A window must lie entirely inside its own period. The earliest validation
  window therefore ends an hour into the validation period instead of borrowing its first 59 rows
  from the training period.

## 5. Scaling

Each feature is standardised to mean 0 and standard deviation 1, then clipped to ±5.

The mean and standard deviation are computed **from the training period only** and stored with the
model. Validation, test and any later data are transformed with those same numbers. Computing them
on all the data, or separately per period, would let information about the future (the general level
of volatility in the test weeks, for example) leak into the inputs.

Clipping limits the influence of a handful of extreme minutes on a 60-step window.

## 6. Windows

A window is 60 consecutive minutes of the 8 scaled features; its label is the label of its last
minute. A window is used only if all 60 rows are complete, which removes every window that touches an
outage.

Windows are tracked as row indices into one shared feature matrix and only turned into tensors when a
model needs them.

## 7. Class balance

The **training** windows are undersampled so that both classes are equally frequent. Without this a
network can lower its loss simply by always answering "not up".

The **validation and test** windows are left exactly as the market produced them. Balancing them, as
the 2021 version did, makes 50 % accuracy the chance level and hides how the model behaves on the real
class mix.

## 8. Model

Three LSTM layers of 128 units, each followed by dropout (0.2) and batch normalisation; a dense layer
of 32 units; one sigmoid output, read as the probability of "up". This is the architecture of the
2021 version with a single-probability output.

Training uses Adam (learning rate 0.001), binary cross-entropy, batches of 64, and stops once the
validation AUC has not improved for three epochs, keeping the best epoch's weights. The random seed
is fixed.

## 9. Baselines

A neural network has to earn its complexity. Every run scores three references on the same windows:

| Baseline | Rule | What beating it shows |
| --- | --- | --- |
| Majority | Always predict the more frequent class | Nothing by itself; it anchors what accuracy means |
| Momentum | "Up" if the target rose over the last `horizon` minutes | The model knows more than "the last move continues" |
| Logistic regression | A linear model on the same 60 x 8 window, flattened | The LSTM's non-linearity and memory add something |

## 10. Metrics

| Metric | Chance level | Notes |
| --- | --- | --- |
| ROC AUC | 0.5 | Probability that a random "up" minute gets a higher score than a random "not up" minute. Independent of threshold and class mix, so it is the headline number. |
| Balanced accuracy | 0.5 | Mean of the recall on each class at a threshold of 0.5. |
| Accuracy | The larger class's share | Reported, but hard to read on its own: always answering "not up" already scores above 50 %. |

All reported scores come from the **test period**, which influences nothing: not the weights, not the
scaling, not the stopping epoch.

## A test that the pipeline does not leak

`tests/test_dataset.py::test_pipeline_finds_no_signal_in_pure_noise` generates random walks, in which
the future is unpredictable by construction, runs them through the full pipeline and fits a model. Its
AUC has to stay at 0.5. Any step that let future prices reach the inputs would push it far above, and
the test would fail. Deliberately breaking the feature code, the scaler and the purge each makes a
test fail; that was checked while writing them.

## What changed from the 2021 version, and why

| 2021 | Now | Effect of the old behaviour |
| --- | --- | --- |
| The loop that normalised features iterated over a leftover global variable, so only the last-loaded pair (ETH-USD) was normalised. | Every feature is transformed, by column name. | Six of the eight inputs reached the network as raw prices and volumes. |
| Each period was scaled with its own mean and standard deviation. | Statistics come from the training period only. | Validation inputs carried information about the validation period as a whole. |
| Percentage change of volume. | `log(1 + volume)`. | A minute following a very quiet one produced changes of thousands of percent. |
| Missing minutes were ignored; a 60-row window could span an outage of days. | Regular grid, short gaps filled, long gaps excluded. | Some "60-minute" windows covered far more than 60 minutes. |
| Validation data was balanced to 50/50. | Only training data is balanced. | Scores could not be compared with the real class mix. |
| One hold-out set, used both to watch training and to report the result. | Separate validation and test periods. | The reported number was also the one being optimised. |
| No reference models. | Majority, momentum and logistic regression. | There was nothing to say whether the result was good. |
| No fixed seed; data shuffled with the global random state. | Seeded end to end. | Runs could not be repeated. |
| `CuDNNLSTM`, positional pandas arguments, a mis-parenthesised checkpoint callback. | Current Keras 3 and pandas APIs. | The script no longer ran on a current installation. |
