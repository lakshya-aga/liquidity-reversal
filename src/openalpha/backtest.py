"""From signal to profit and loss.

Timing is the part that decides whether a fast signal is real:

  next_open    decide after the close of day t, trade at the open of t+1 (the default)
  next_close   decide after the close of day t, trade at the close of t+1
  same_close   trade at the very close the signal is computed from: not possible,
               shown only to measure how much of the profit is out of reach
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import Market
from .operators import group_demean

YEAR = 252
EXECUTIONS = ("next_open", "next_close", "same_close")


def to_weights(signal: pd.DataFrame, groups: pd.Series, max_weight: float = 0.02) -> pd.DataFrame:
    """Dollar-neutral within each group; absolute weights add up to 1."""
    w = group_demean(signal, groups)
    w = w.div(w.abs().sum(axis=1).replace(0, np.nan), axis=0)
    w = w.clip(-max_weight, max_weight)
    return w.div(w.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)


def held_returns(m: Market, execution: str) -> pd.DataFrame:
    """Return earned by weights decided on day t, on row t."""
    if execution == "next_open":
        return m.open.shift(-2) / m.open.shift(-1) - 1
    if execution == "next_close":
        return m.close_adj.shift(-2) / m.close_adj.shift(-1) - 1
    if execution == "same_close":
        return m.close_adj.shift(-1) / m.close_adj - 1
    raise ValueError(f"execution must be one of {EXECUTIONS}")


@dataclass
class Result:
    gross: pd.Series             # daily profit per unit of gross exposure
    turnover: pd.Series          # traded value per unit of gross exposure
    names: pd.Series             # stocks held

    def net(self, cost_bps: float = 0.0) -> pd.Series:
        return self.gross - self.turnover * cost_bps / 1e4

    def break_even_bps(self) -> float:
        """Cost per dollar traded that would eat the whole profit."""
        return 1e4 * self.gross.mean() / self.turnover.mean()


def run(weights: pd.DataFrame, m: Market, execution: str = "next_open") -> Result:
    earned = held_returns(m, execution)
    # Free data has the odd broken bar. A one-day move beyond this is far more often an error than a trade.
    earned = earned.where(earned.abs() < 1.0)
    gross = (weights * earned).sum(axis=1)
    turnover = weights.diff().abs().sum(axis=1)
    keep = (weights.abs().sum(axis=1) > 0) & (earned.notna().sum(axis=1) > 0)
    return Result(gross[keep], turnover[keep], (weights != 0).sum(axis=1)[keep])


def summary(pnl: pd.Series, turnover: pd.Series | None = None) -> dict[str, float]:
    """Yearly figures. Return is on the long side's capital (half the gross exposure)."""
    curve = pnl.cumsum()
    out = {
        "Sharpe": sharpe(pnl), "Return": 2 * YEAR * pnl.mean(), "Volatility": 2 * np.sqrt(YEAR) * pnl.std(),
        "Max drawdown": 2 * (curve.cummax() - curve).max(), "Days up": (pnl > 0).mean(),
        "t-stat": pnl.mean() / pnl.std() * np.sqrt(len(pnl)),
    }
    if turnover is not None:
        out["Turnover"] = turnover.mean()
    return out


def sharpe(pnl: pd.Series) -> float:
    return float(np.sqrt(YEAR) * pnl.mean() / pnl.std()) if pnl.std() > 0 else float("nan")


def sharpe_interval(pnl: pd.Series, block: int = 21, draws: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval from resampling whole months, which keeps the runs of good and bad days."""
    x = pnl.to_numpy()
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(x) - block, (draws, len(x) // block))
    sample = x[starts[..., None] + np.arange(block)].reshape(draws, -1)
    s = np.sqrt(YEAR) * sample.mean(axis=1) / sample.std(axis=1)
    return float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975))
