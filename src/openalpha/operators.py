"""The building blocks of the signal. Tables are days x stocks.

`ts_*` functions look back along time and never forward; the others compare
stocks on the same day. Missing values are skipped, not filled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ts_mean(x: pd.DataFrame, d: int) -> pd.DataFrame:
    return x.rolling(d, min_periods=1).mean()


def ts_sum(x: pd.DataFrame, d: int) -> pd.DataFrame:
    return x.rolling(d, min_periods=1).sum()


def ts_std(x: pd.DataFrame, d: int) -> pd.DataFrame:
    s = x.rolling(d, min_periods=max(2, d // 2)).std(ddof=0)
    return s.where(s > 0)


def ts_zscore(x: pd.DataFrame, d: int) -> pd.DataFrame:
    """How unusual today is against the stock's own last d days."""
    return (x - x.rolling(d, min_periods=max(2, d // 2)).mean()) / ts_std(x, d)


def ts_rank(x: pd.DataFrame, d: int) -> pd.DataFrame:
    """Today's place among the last d days: 0 = lowest, 1 = highest."""
    window = x.rolling(d, min_periods=max(2, d // 2))
    return (window.rank() - 1) / (window.count() - 1)


def ts_decay_linear(x: pd.DataFrame, d: int) -> pd.DataFrame:
    """Weighted mean of the last d days, today counting most. Gaps count as zero."""
    total = sum((d - lag) * x.shift(lag).fillna(0.0) for lag in range(d)) / (d * (d + 1) / 2)
    return total.where(x.rolling(d, min_periods=1).count() > 0)


def hold_when(trigger: pd.DataFrame, x: pd.DataFrame) -> pd.DataFrame:
    """Take x on days the trigger is on; otherwise keep the last value taken."""
    return x.where(trigger).ffill()


def rank(x: pd.DataFrame) -> pd.DataFrame:
    """Place among all stocks that day, from 0 to 1."""
    return (x.rank(axis=1) - 1).div(x.count(axis=1) - 1, axis=0)


def _by_group(x: pd.DataFrame, groups: pd.Series):
    return x.T.groupby(groups.reindex(x.columns).values)


def group_rank(x: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Place among the stocks of the same group, from 0 to 1. A stock alone in its group gets 0.5."""
    g = _by_group(x, groups)
    n = g.transform("count")
    r = (g.rank() - 1) / (n - 1).where(n > 1)
    return r.where(n > 1, 0.5).where(x.T.notna()).T


def group_demean(x: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    return (x.T - _by_group(x, groups).transform("mean")).T
