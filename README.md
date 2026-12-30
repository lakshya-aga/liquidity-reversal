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
| 288 other ways to trade it, after costs by company size: the 10 best on 2015-2020 | 0.75 on average, then -0.36 from 2021 |
| 16,236 settings of the signal, after costs: the best on 2015-2020 | 0.89, then 0.24 from 2021 |

### Why 3.61 there and 0.77 here?

The formula is the same; the test is not. Adding back what a simulator may assume, one step at a time:

| | Sharpe |
| --- | --- |
| Trading at the next open | 0.77 |
| ...at the same close the signal uses | 1.26 |
| ...with 20 common risk factors removed as well | 1.62 |
| ...and by period: 2015-2018 / 2019-2022 / 2023-2026 | 3.01 / 1.29 / 1.57 |

BRAIN also has twice as many stocks, more small ones, and better data, and the years its figure covers aren't known here. The
formula was also picked as one of the best of thousands, which flatters any result. Neither 3.61 nor 0.77 includes
trading costs, and with about 60% of the portfolio replaced every day, costs decide it.

### Can it be made to pay?

Not on its own. One family of variants did make money after costs in both periods: rare, extreme shocks in small companies. But
75% of the profit of the version examined came from ten weeks around the Covid crash, and it buys exactly the kind of company whose
failures are missing from free data.

### Is there a better setting?

A search over 16,236 of them found none that means anything. The best over all years has a net Sharpe ratio of 0.66, but if every
setting were worthless, the best of so many would still typically show 0.71. Choosing again each January with past data only gives
0.25, with a 95% interval of -0.41 to 0.85.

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

The notebook runs the grid search on first use, which adds a few minutes and needs about 3 GB of memory.

The second command downloads about 13 years of daily prices for 1,500 stocks, once. It takes a few minutes and needs no key.
Yahoo revises its data and index members change, so your numbers will differ a little.

## What is where

| | |
| --- | --- |
| `src/openalpha/data.py` | download, cleaning, and who was in the index when |
| `src/openalpha/operators.py` | rolling and cross-sectional building blocks |
| `src/openalpha/signal.py` | the signal |
| `src/openalpha/backtest.py` | weights, execution timing, costs, statistics |
| `src/openalpha/experiments.py` | removing risk factors, and the 288 variants |
| `src/openalpha/gridsearch.py` | the 16,236 settings, yearly re-choosing, and the luck check |
| `tests/` | includes a check that changing future prices never changes past positions |

```bash
.venv/bin/python -m pytest -q
```

## Limits

- **Missing companies.** Yahoo has no prices for most companies that went bust or were bought. A strategy that buys losers
  looks better than it was.
- **Index membership is partly known.** Joining dates come from Wikipedia and exist for 77% of the stocks; the rest are
  treated as members throughout. Sub-industries are today's, not those of the time.
- **Costs are assumptions:** a flat rate, or 2, 4 and 10 bps for large, mid-sized and small companies. Real spreads vary by stock
  and day, and shorting costs money too.
- **Not a clean out-of-sample test.** The signal was found by a search that probably saw much of the same period.

## Data

Prices come from Yahoo Finance through [yfinance](https://github.com/ranaroussi/yfinance), and index members from Wikipedia. Yahoo's data is
for personal use, so it isn't included here.

Research and education only, not investment advice.
