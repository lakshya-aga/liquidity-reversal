"""Free data: S&P 1500 members and sub-industries from Wikipedia, daily bars from Yahoo Finance.

    python -m openalpha.data          download everything into data/ (a few minutes, once)

The bars are for personal research; Yahoo's terms don't allow passing them on,
so data/ stays out of git and everyone downloads their own copy.
"""

from __future__ import annotations

import io
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATA = Path(__file__).resolve().parents[2] / "data"
START = "2014-01-01"
INDEXES = ("500", "400", "600")
FIELDS = ("Open", "High", "Low", "Close", "Adj Close", "Volume")
BATCH = 100


def _yahoo(symbol: str) -> str:
    return str(symbol).strip().replace(".", "-")


def fetch_members() -> pd.DataFrame:
    """Today's S&P 1500: ticker, name, sector, sub-industry, index, and when it first joined.

    `since` is the earliest date a stock is known to have entered any of the three
    indexes; NaT means no record of it joining, so it counts as a member throughout.
    """
    rows, joined = [], []
    for name in INDEXES:
        url = f"https://en.wikipedia.org/wiki/List_of_S%26P_{name}_companies"
        page = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (research notebook)"}, timeout=60)
        page.raise_for_status()
        for table in pd.read_html(io.StringIO(page.text)):
            if isinstance(table.columns, pd.MultiIndex):          # the list of index changes
                changes = pd.DataFrame({"ticker": table[("Added", "Ticker")], "date": table.iloc[:, 0]})
                joined.append(changes.dropna())
            elif "GICS Sub-Industry" in table.columns:
                part = table.rename(columns={"Symbol": "ticker", "Security": "name", "GICS Sector": "sector",
                                             "GICS Sub-Industry": "subindustry"})
                rows.append(part[["ticker", "name", "sector", "subindustry"]].assign(index=f"S&P {name}"))
                if "Date added" in part:
                    joined.append(part.rename(columns={"Date added": "date"})[["ticker", "date"]].dropna())
    members = pd.concat(rows, ignore_index=True)
    members["ticker"] = members["ticker"].map(_yahoo)
    members = members.drop_duplicates("ticker").set_index("ticker")
    moves = pd.concat(joined, ignore_index=True)
    moves["ticker"] = moves["ticker"].map(_yahoo)
    moves["date"] = pd.to_datetime(moves["date"].astype(str), errors="coerce", format="mixed")
    members["since"] = moves.dropna().groupby("ticker")["date"].min().reindex(members.index)
    return members


def fetch_bars(tickers: list[str], start: str = START, end: str | None = None) -> dict[str, pd.DataFrame]:
    """Daily bars, one table per field (days x tickers). Failed batches are retried once."""
    import yfinance as yf

    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    parts: list[pd.DataFrame] = []

    def get(batch: list[str]) -> set[str]:
        got = yf.download(batch, start=start, end=end, auto_adjust=False, progress=False, threads=True, group_by="column")
        got = got.dropna(axis=1, how="all")
        if got.empty:
            return set()
        parts.append(got)
        return set(got["Close"].columns) if "Close" in got.columns.get_level_values(0) else set()

    have: set[str] = set()
    for attempt in range(2):
        todo = [t for t in tickers if t not in have]
        for i in range(0, len(todo), BATCH):
            have |= get(todo[i:i + BATCH])
            print(f"  pass {attempt + 1}: {len(have)}/{len(tickers)} tickers", flush=True)
            time.sleep(1)
        if len(have) == len(tickers):
            break
    bars = pd.concat(parts, axis=1)
    bars = bars.loc[:, ~bars.columns.duplicated()]
    return {f: bars[f].sort_index().sort_index(axis=1) for f in FIELDS}


def download(folder: Path = DATA) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    members = fetch_members()
    print(f"{len(members)} members, {members.subindustry.nunique()} sub-industries")
    bars = fetch_bars(list(members.index))
    for name, table in bars.items():
        table.to_parquet(folder / f"{name.lower().replace(' ', '_')}.parquet")
    members.to_parquet(folder / "members.parquet")
    print(f"saved {len(bars['Close'])} days x {bars['Close'].shape[1]} stocks to {folder}")


@dataclass
class Market:
    """Everything the signal and the backtest need, on one set of dates and tickers."""

    open: pd.DataFrame          # split- and dividend-adjusted
    close_adj: pd.DataFrame     # split- and dividend-adjusted
    high: pd.DataFrame          # split-adjusted, comparable with `close`
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    members: pd.DataFrame
    tradable: pd.DataFrame      # in the index, priced, and traded that day

    @property
    def returns(self) -> pd.DataFrame:
        return self.close_adj.pct_change(fill_method=None)

    @property
    def dollar_volume(self) -> pd.DataFrame:
        return self.close * self.volume


def clean(bars: dict[str, pd.DataFrame], members: pd.DataFrame, min_price: float = 1.0) -> Market:
    """Drop impossible bars and mark when each stock could really have been traded."""
    b = {k: bars[k].astype(np.float64) for k in FIELDS}
    hi, lo, cl, op = b["High"], b["Low"], b["Close"], b["Open"]
    slack = 1.001                                                  # rounding in the source
    ok = (lo > 0) & (hi * slack >= cl) & (lo <= cl * slack) & (hi * slack >= op) & (lo <= op * slack) & (b["Volume"] > 0)
    # A day most stocks have no bar for is not a trading day.
    days = ok.sum(axis=1) > 0.5 * ok.sum(axis=1).rolling(21, min_periods=1, center=True).median()
    b = {k: v.where(ok).loc[days] for k, v in b.items()}
    adjust = b["Adj Close"] / b["Close"]
    names = [t for t in b["Close"].columns if t in members.index]
    since = members["since"].reindex(names)
    joined = pd.DataFrame({t: b["Close"].index >= since[t] if pd.notna(since[t]) else True for t in names},
                          index=b["Close"].index)
    tradable = joined & (b["Close"][names] >= min_price)
    return Market(open=(b["Open"] * adjust)[names], close_adj=b["Adj Close"][names], high=b["High"][names],
                  low=b["Low"][names], close=b["Close"][names], volume=b["Volume"][names],
                  members=members.loc[names], tradable=tradable)


def load(folder: Path = DATA) -> Market:
    if not (folder / "members.parquet").exists():
        raise FileNotFoundError("No data yet. Run: python -m openalpha.data")
    bars = {f: pd.read_parquet(folder / f"{f.lower().replace(' ', '_')}.parquet") for f in FIELDS}
    return clean(bars, pd.read_parquet(folder / "members.parquet"))


if __name__ == "__main__":
    download()
