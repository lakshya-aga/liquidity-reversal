"""The signal: two reversals that disagree about where the overreaction shows.

A. Intraday rejection. Compare the close with the middle of the day's range. A
   stock that closes near its low has sold off into the close and tends to bounce.
   Scaled by the stock's own volatility, and only updated on busy days.
B. Illiquidity shock. When a stock moves a lot on little money (a jump in the
   Amihud ratio |return| / dollar volume), the move is price pressure rather than
   news, and the last three days' return tends to reverse.

A is compared within sub-industries and counts double.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .data import Market
from .operators import group_rank, hold_when, rank, ts_decay_linear, ts_mean, ts_rank, ts_std, ts_sum, ts_zscore


@dataclass(frozen=True)
class Params:
    vol_days: int = 20            # volatility and normal volume
    busy_days: int = 60           # today's volume against this many days
    busy_level: float = 0.5       # "busy" = above this place in its own history
    illiq_days: int = 5
    shock_days: int = 100
    shock_level: float = 1.3      # standard deviations
    reversal_days: int = 3
    weight_a: float = 2.0
    weight_b: float = 1.0


def components(m: Market, p: Params = Params()) -> dict[str, pd.DataFrame]:
    """Parts A and B, each ranked 0 to 1 across stocks."""
    on = m.tradable
    high, low, close, volume = (x.where(on) for x in (m.high, m.low, m.close, m.volume))
    returns = m.returns.where(on)
    group = m.members["subindustry"]

    rejection = ((high + low) / 2 - close) / (close * ts_std(returns, p.vol_days))
    busy = ts_rank(volume / ts_mean(volume, p.vol_days), p.busy_days) > p.busy_level
    a = rank(group_rank(ts_decay_linear(hold_when(busy, rejection), 2), group).where(on))

    illiquidity = ts_mean(returns.abs() / (close * volume), p.illiq_days)
    shock = ts_zscore(illiquidity, p.shock_days)
    reversal = ts_decay_linear(-rank(ts_sum(returns, p.reversal_days).where(on)) * rank(shock.where(on)), 2)
    b = rank(hold_when(shock > p.shock_level, reversal).where(on))
    return {"A": a, "B": b}


def signal(m: Market, p: Params = Params()) -> pd.DataFrame:
    """The combined signal. A stock with only one part available uses that one alone."""
    c = components(m, p)
    total = p.weight_a * c["A"].fillna(0.0) + p.weight_b * c["B"].fillna(0.0)
    return total.where(m.tradable & (c["A"].notna() | c["B"].notna()))


def one_day_reversal(m: Market) -> pd.DataFrame:
    """The benchmark everyone knows: yesterday's losers against yesterday's winners."""
    return rank(-m.returns.where(m.tradable))
