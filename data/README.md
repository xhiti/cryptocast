# Data

`raw/` holds one-minute price bars for four cryptocurrency pairs quoted in US dollars. The files are
kept byte-for-byte as they were obtained; all cleaning happens in code
([`cryptocast.data`](../src/cryptocast/data.py)), never by editing them.

## Files

| File | Rows | First bar (UTC) | Last bar (UTC) |
| --- | ---: | --- | --- |
| `raw/BTC-USD.csv` | 97,724 | 2018-06-14 09:31 | 2018-08-25 16:40 |
| `raw/ETH-USD.csv` | 102,831 | 2018-06-14 09:32 | 2018-08-25 16:41 |
| `raw/LTC-USD.csv` | 101,883 | 2018-06-14 09:31 | 2018-08-25 16:41 |
| `raw/BCH-USD.csv` | 92,225 | 2018-06-14 09:31 | 2018-08-25 16:41 |

## Format

Comma-separated, no header row, one row per minute:

| Position | Name | Meaning |
| ---: | --- | --- |
| 1 | `time` | Start of the minute as Unix time in seconds |
| 2 | `low` | Lowest traded price in the minute |
| 3 | `high` | Highest traded price in the minute |
| 4 | `open` | First traded price in the minute |
| 5 | `close` | Last traded price in the minute |
| 6 | `volume` | Amount of the coin traded in the minute |

Only `close` and `volume` are used.

## Things to know before using it

**A row exists only for a minute in which something traded.** No file contains a zero-volume row.
Over the 104,109 minutes that all four files cover, this many have no bar:

| Pair | Minutes without a bar | Share |
| --- | ---: | ---: |
| BTC-USD | 6,386 | 6.1 % |
| ETH-USD | 1,279 | 1.2 % |
| LTC-USD | 2,228 | 2.1 % |
| BCH-USD | 11,886 | 11.4 % |

Most of these are single quiet minutes, and the loader treats them as "price unchanged, volume zero".

**Two outages are not quiet minutes.**

- All four files stop for about fifteen and a half hours on 2018-08-01, from 06:13 to 21:42 UTC.
- `BTC-USD.csv` has a second hole of 5,353 minutes (3.7 days), from 2018-08-06 23:06 to
  2018-08-10 16:20 UTC.

The loader does not carry a price across more than `max_gap_minutes` (default 5) empty minutes, so no
training or test window spans an outage. Because Bitcoin feeds every model as an input, its 3.7-day
hole removes those days for every target.

**Rows are not perfectly ordered.** A handful of rows appear out of time order (1 in ETH-USD, 1 in
LTC-USD, 9 in BCH-USD). The loader sorts before use. There are no duplicate timestamps.

**It is a short, old sample.** Ten weeks of mid-2018. Whatever a model learns here says nothing
reliable about any other period.

Run `cryptocast data` to reproduce these figures and see the resulting train, validation and test
periods.

## Origin and licence

The files are the "cryptocurrency pricing training dataset"
([`crypto_data.zip`](https://pythonprogramming.net/static/downloads/machine-learning-data/crypto_data.zip))
that accompanies part 8 of the *Deep Learning basics with Python, TensorFlow and Keras* tutorial
series on
[pythonprogramming.net](https://pythonprogramming.net/cryptocurrency-recurrent-neural-network-deep-learning-python-tensorflow-keras),
which the 2021 version of this project followed. The tutorial names neither the exchange the data
was collected from nor a licence for it.

The MIT licence of this repository covers the code only, not these files. They are included so that
the experiments can be reproduced exactly. If you hold rights to this data and want it removed,
please open an issue.
