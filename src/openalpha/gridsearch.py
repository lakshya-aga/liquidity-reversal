"""A large grid search, and the checks that say whether its winner means anything.

    python -m openalpha.gridsearch        writes results/grid.parquet (a few minutes)

Every combination is charged costs by company size (`experiments.ASSUMED_COST`)
and trades at the next open. The daily profit of each one is kept, because the
checks need it: the best of thousands always looks good on the data it was
picked from.
"""

from __future__ import annotations

import itertools
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest as bt
from .data import Market, load
from .experiments import ASSUMED_COST
from .operators import group_rank, hold_when, rank, ts_decay_linear, ts_mean, ts_rank, ts_std, ts_sum, ts_zscore

RESULTS = Path(__file__).resolve().parents[2] / "results"
GRID = {
    "vol_days": (10, 20, 40),                # part A: volatility and normal volume
    "busy_level": (0.0, 0.5, 0.8),           # part A: how busy a day must be
    "shock_days": (60, 100, 250),            # part B: window of the shock
    "shock_level": (1.0, 1.3, 2.0, 2.5),     # part B: size of the shock
    "reversal_days": (1, 3, 5, 10),          # part B: the move that is faded
    "weight_a": (1 / 3, 1 / 2, 2 / 3),       # share of part A; 0 and 1 are added on their own
    "speed": (1.0, 0.25, 0.1, 0.05),         # part of the way to the new portfolio each day
    "companies": ("all", "S&P 500", "S&P 600"),
}


def part_a(m: Market, vol_days: int, busy_level: float) -> pd.DataFrame:
    on = m.tradable
    close, volume = m.close.where(on), m.volume.where(on)
    middle = (m.high.where(on) + m.low.where(on)) / 2
    rejection = (middle - close) / (close * ts_std(m.returns.where(on), vol_days))
    busy = ts_rank(volume / ts_mean(volume, vol_days), 60) > busy_level
    return rank(group_rank(ts_decay_linear(hold_when(busy, rejection), 2), m.members["subindustry"]).where(on))


def part_b(m: Market, shock_days: int, shock_level: float, reversal_days: int) -> pd.DataFrame:
    on = m.tradable
    returns = m.returns.where(on)
    shock = ts_zscore(ts_mean(returns.abs() / m.dollar_volume.where(on), 5), shock_days)
    faded = ts_decay_linear(-rank(ts_sum(returns, reversal_days).where(on)) * rank(shock.where(on)), 2)
    return rank(hold_when(shock > shock_level, faded).where(on))


def _prepare(x: pd.DataFrame, groups: np.ndarray, member: np.ndarray, speed: float) -> np.ndarray:
    """Neutral within groups, unit size, then smoothed. All linear, so parts can be mixed afterwards."""
    v = np.where(member, x.to_numpy(np.float32), np.nan)
    out = np.zeros_like(v)
    for g in range(groups.max() + 1):
        cols = np.flatnonzero(groups == g)
        block = v[:, cols]
        ok = np.isfinite(block)
        n = ok.sum(axis=1, keepdims=True)
        out[:, cols] = np.where(ok, block - np.where(ok, block, 0).sum(axis=1, keepdims=True) / np.maximum(n, 1), 0)
    out /= np.maximum(np.abs(out).sum(axis=1, keepdims=True), 1e-9)
    if speed < 1:
        for t in range(1, len(out)):
            out[t] = speed * out[t] + (1 - speed) * out[t - 1]
    return out


def search(m: Market, start: str = "2015-01-01", grid: dict = GRID, workers: int = 6) -> tuple[pd.DataFrame, np.ndarray, pd.DatetimeIndex]:
    """Returns (settings with turnover, daily net profit [combinations x days], dates)."""
    earned = bt.held_returns(m, "next_open")
    earned = earned.where(earned.abs() < 1.0)
    keep = (earned.notna().any(axis=1) & (earned.index >= start)).to_numpy()
    earned = earned.fillna(0.0).to_numpy(np.float32)[keep]
    cost = (m.members["index"].map(ASSUMED_COST).to_numpy() / 1e4).astype(np.float32)
    groups = pd.factorize(m.members["subindustry"])[0]
    index = m.members["index"].to_numpy()
    keys_a = list(itertools.product(grid["vol_days"], grid["busy_level"]))
    keys_b = list(itertools.product(grid["shock_days"], grid["shock_level"], grid["reversal_days"]))
    with ThreadPoolExecutor(workers) as pool:
        raw_a = list(pool.map(lambda k: part_a(m, *k), keys_a))
        raw_b = list(pool.map(lambda k: part_b(m, *k), keys_b))
        rows: list[tuple] = []
        profits: list[np.ndarray] = []
        for companies, speed in itertools.product(grid["companies"], grid["speed"]):
            member = np.ones(len(index), bool) if companies == "all" else index == companies
            ready = lambda x: _prepare(x, groups, member, speed)[keep]  # noqa: E731
            a, b = list(pool.map(ready, raw_a)), list(pool.map(ready, raw_b))
            jobs = [(i, j, s) for i in range(len(a)) for j in range(len(b)) for s in grid["weight_a"]]
            jobs += [(i, None, 1.0) for i in range(len(a))] + [(None, j, 0.0) for j in range(len(b))]

            def one(job):
                i, j, share = job
                w = a[i] if j is None else b[j] if i is None else share * a[i] + (1 - share) * b[j]
                w = w / np.maximum(np.abs(w).sum(axis=1, keepdims=True), 1e-9)
                traded = np.abs(np.diff(w, axis=0, prepend=w[:1]))
                return (w * earned).sum(axis=1) - traded @ cost, float(traded.sum(axis=1).mean())

            for (i, j, share), (net, turnover) in zip(jobs, pool.map(one, jobs)):
                rows.append((*(keys_a[i] if i is not None else (None, None)),
                             *(keys_b[j] if j is not None else (None, None, None)), share, speed, companies, turnover))
                profits.append(net.astype(np.float32))
    return pd.DataFrame(rows, columns=[*GRID, "turnover"]), np.array(profits), m.close.index[keep]


def sharpes(profits: np.ndarray) -> np.ndarray:
    spread = profits.std(axis=1)
    return np.sqrt(bt.YEAR) * profits.mean(axis=1) / np.where(spread > 0, spread, np.nan)


def walk_forward(profits: np.ndarray, dates: pd.DatetimeIndex, first_year: int = 2018) -> tuple[pd.Series, pd.Series]:
    """Each January pick the best so far, and trade it for that year. Returns (daily profit, pick per year)."""
    out, picks = [], {}
    for year in range(first_year, dates.year.max() + 1):
        past, now = dates.year < year, dates.year == year
        picks[year] = int(np.nanargmax(sharpes(profits[:, past])))
        out.append(pd.Series(profits[picks[year], now], index=dates[now]))
    return pd.concat(out), pd.Series(picks)


def luck(profits: np.ndarray, block: int = 21, draws: int = 200, seed: int = 0) -> np.ndarray:
    """Best Sharpe ratio of the whole grid if no combination had any profit at all.

    Whole months are resampled, the same ones for every combination, after taking out
    each one's own average (White's reality check). Compare the real best with these.
    """
    rng = np.random.default_rng(seed)
    days = profits.shape[1]
    months = days // block
    zero = profits[:, :months * block] - profits[:, :months * block].mean(axis=1, keepdims=True)
    cube = zero.reshape(len(zero), months, block)
    total, squares = cube.sum(axis=2), (cube ** 2).sum(axis=2)
    count = np.stack([np.bincount(rng.integers(0, months, months), minlength=months) for _ in range(draws)], axis=1)
    mean = total @ count / (months * block)
    spread = np.sqrt(np.maximum(squares @ count / (months * block) - mean ** 2, 1e-20))
    return np.nanmax(np.sqrt(bt.YEAR) * mean / spread, axis=0)


def main() -> None:
    began = time.time()
    table, profits, dates = search(load())
    RESULTS.mkdir(exist_ok=True)
    table.to_parquet(RESULTS / "grid.parquet")
    np.savez_compressed(RESULTS / "grid_profits.npz", profits=profits, dates=dates.to_numpy())
    print(f"{len(table):,} combinations in {(time.time() - began) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
