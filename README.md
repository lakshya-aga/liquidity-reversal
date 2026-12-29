# Does a reversal signal survive free data, real timing and trading costs?

On WorldQuant BRAIN, simulated on the 3,000 most liquid US stocks, this price-reversal signal has a Sharpe ratio of
**3.61**. This project rebuilds it on free data and finds out what is left when it is tested the way it would have to
be traded.

**It isn't tradable.** Before costs the Sharpe ratio is 0.77 (95% interval 0.21 to 1.59). A trading cost of about
one basis point removes all of it.

| What was checked | Result (Jan 2015 to Dec 2026) |
| --- | --- |
| WorldQuant BRAIN, top 3,000 US stocks by liquidity (its own simulator, data and period) | Sharpe 3.61 |
| Trade at the same close the signal uses (impossible) | Sharpe 1.26 |
| Trade at the next open | Sharpe 0.77 |
| ...in large / mid / small companies | 0.29 / -0.03 / 0.97 |
| ...after 1 / 2 / 5 bps of cost | 0.03 / -0.71 / -2.93 |
| Trade today's index members in the past (a common mistake) | 0.90 |
| Slower trading, chosen on 2015-2020, after 2 bps | 0.55, then -0.07 from 2021 |

### Why 3.61 there and 0.77 here?

The formula is the same; the test is not. This project can't separate the causes, but these differ:

- **Stocks.** BRAIN's 3,000 against at most 1,500 here. The signal works mainly in small companies, and this list has fewer.
- **Data.** BRAIN has institutional data. Free data has gaps, and its opening and closing prices are less exact.
- **Risk control.** Here the portfolio is neutral within sub-industries. BRAIN can also remove other risk factors, which
  lowers volatility and raises the Sharpe ratio.
- **Timing and period.** The two simulators may not trade at the same moment, or cover the same years.

Neither figure includes trading costs, and costs are what decide it: turnover is about 60% a day.

The reasoning and charts are in [the notebook](notebooks/illiquidity_reversal.ipynb).

## The signal

1. **Intraday rejection:** closing near the day's low tends to be followed by a bounce, and near the high by a dip.
2. **Illiquidity shock:** a big move on little trading tends to reverse.

Stocks are ranked on both, compared within their sub-industry, and held long and short in equal amounts.

## Run it

Needs [uv](https://docs.astral.sh/uv/) or any Python 3.11+.

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
```
```bash
.venv/bin/python -m openalpha.data
```
```bash
.venv/bin/jupyter lab notebooks/illiquidity_reversal.ipynb
```

The second command downloads about 13 years of daily prices for 1,500 stocks, once. It takes a few minutes and needs no key.
Yahoo revises its data and index members change, so your numbers will differ a little.

## What is where

| | |
| --- | --- |
| `src/openalpha/data.py` | download, cleaning, and who was in the index when |
| `src/openalpha/operators.py` | rolling and cross-sectional building blocks |
| `src/openalpha/signal.py` | the signal |
| `src/openalpha/backtest.py` | weights, execution timing, costs, statistics |
| `tests/` | includes a check that changing future prices never changes past positions |

```bash
.venv/bin/python -m pytest -q
```

## Limits

- **Missing companies.** Yahoo has no prices for most companies that went bust or were bought. A strategy that buys losers
  looks better than it was.
- **Index membership is partly known.** Joining dates come from Wikipedia and exist for 77% of the stocks; the rest are
  treated as members throughout. Sub-industries are today's, not those of the time.
- **Costs are a flat rate.** Real spreads vary by stock and day, and shorting costs money too.
- **Not a clean out-of-sample test.** The signal was found by a search that probably saw much of the same period.

## Data

Prices come from Yahoo Finance through [yfinance](https://github.com/ranaroussi/yfinance), and index members from Wikipedia. Yahoo's data is
for personal use, so it isn't included here.

Research and education only, not investment advice.
