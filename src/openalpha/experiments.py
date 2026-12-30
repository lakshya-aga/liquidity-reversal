"""Two follow-up questions: what explains the gap to the platform, and can the signal be made to pay?"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import backtest as bt
from . import signal as sg
from .data import Market
from .operators import group_demean, ts_mean, ts_std, ts_sum, ts_zscore

# One-way cost in basis points: half the spread and some slippage. Round-number assumptions, not measurements.
ASSUMED_COST = {"S&P 500": 2.0, "S&P 400": 4.0, "S&P 600": 10.0}


def remove_factors(weights: pd.DataFrame, m: Market, count: int = 20, lookback: int = 252, refit: int = 21) -> pd.DataFrame:
    """Take out the portfolio's exposure to the `count` strongest common movements in returns.

    The movements are principal components of the last `lookback` days, estimated
    again every `refit` days and only ever used on later ones.
    """
    r = m.returns.where(m.tradable).fillna(0.0).clip(-0.25, 0.25).to_numpy()
    on = m.tradable.to_numpy()
    out = weights.to_numpy().copy()
    for t in range(lookback, len(r), refit):
        use = on[t] & (on[t - lookback:t].mean(axis=0) > 0.5)
        past = r[t - lookback:t][:, use]
        past = past - past.mean(axis=0)
        _, v = np.linalg.eigh(past @ past.T)
        factors = past.T @ v[:, -count:]
        factors /= np.linalg.norm(factors, axis=0)
        block = out[t:t + refit][:, use]
        cleaned = np.zeros_like(out[t:t + refit])
        cleaned[:, use] = block - (block @ factors) @ factors.T
        out[t:t + refit] = cleaned
    w = pd.DataFrame(out, weights.index, weights.columns)
    return w.div(w.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)


def tail_book(signal: pd.DataFrame, share: float, min_stocks: int = 40) -> np.ndarray:
    """Equal amounts in the top and bottom `share` of stocks; nothing on days with too few to choose from."""
    place = signal.rank(axis=1, pct=True).to_numpy()
    enough = np.isfinite(place).sum(axis=1, keepdims=True) >= min_stocks
    top, bottom = (place > 1 - share) & enough, (place <= share) & enough
    return (top / np.maximum(top.sum(axis=1, keepdims=True), 1) - bottom / np.maximum(bottom.sum(axis=1, keepdims=True), 1)) / 2


def hold(book: np.ndarray, days: int) -> np.ndarray:
    """Average of the last `days` books: each day's picks are kept for that long."""
    total = np.vstack([np.zeros(book.shape[1]), np.cumsum(book, axis=0)])
    out = total[1:].copy()
    out[days:] = total[days + 1:] - total[1:-days]
    return out / days


def ideas(m: Market) -> dict[str, pd.DataFrame]:
    """The signal, its parts, and simpler or more selective relatives."""
    on, group = m.tradable, m.members["subindustry"]
    parts = sg.components(m)
    returns = m.returns.where(on)
    relative = group_demean(returns, group)
    shock = ts_zscore(ts_mean(returns.abs() / m.dollar_volume.where(on), 5), 100)
    reversal = -ts_sum(relative, 3) / (ts_std(relative, 20) * np.sqrt(3))
    out = {"A and B": group_demean(sg.signal(m), group), "A": group_demean(parts["A"], group),
           "B": group_demean(parts["B"], group), "3-day reversal": reversal,
           "reversal after a shock": reversal.where(shock > 1.3), "after a big shock": reversal.where(shock > 2.5)}
    return {k: v.where(on) for k, v in out.items()}


def variants(m: Market, split: str = "2021-01-01", start: str = "2015-01-01") -> tuple[pd.DataFrame, dict[tuple, pd.Series]]:
    """Every combination of signal, selectivity, company size, calm or volatile market, and holding period.

    Returns a table with net Sharpe ratios before and after `split`, and the daily
    net profit of each variant.
    """
    earned = bt.held_returns(m, "next_open")
    earned = earned.where(earned.abs() < 1.0)
    keep = (earned.notna().any(axis=1) & (earned.index >= start)).to_numpy()
    first = keep & (earned.index < split)
    second = keep & (earned.index >= split)
    earned = earned.fillna(0.0).to_numpy()
    cost = m.members["index"].map(ASSUMED_COST).to_numpy() / 1e4
    index = m.members["index"].to_numpy()
    market = m.returns.where(m.tradable).mean(axis=1).rolling(21).std()
    volatile = (market > market.rolling(252, min_periods=126).median()).to_numpy()[:, None]

    rows, profits = [], {}
    for (name, x), share, companies, only_volatile in itertools.product(
            ideas(m).items(), (0.02, 0.10), ("all", "S&P 500", "S&P 600"), (False, True)):
        chosen = x if companies == "all" else x.where(np.broadcast_to(index == companies, x.shape))
        book = tail_book(chosen, share)
        if only_volatile:
            book = book * volatile
        for days in (1, 3, 5, 10):
            w = hold(book, days)
            traded = np.abs(np.diff(w, axis=0, prepend=0.0))
            net = (w * earned).sum(axis=1) - (traded * cost).sum(axis=1)
            key = (name, share, companies, only_volatile, days)
            profits[key] = pd.Series(net[keep], index=m.close.index[keep])
            rows.append((*key, traded[keep].sum(axis=1).mean(), np.abs(w[keep]).sum(axis=1).mean(),
                         bt.sharpe(pd.Series(net[first])), bt.sharpe(pd.Series(net[second]))))
    table = pd.DataFrame(rows, columns=["signal", "share", "companies", "volatile only", "days held", "turnover", "invested",
                                        "first", "second"])
    return table, profits
