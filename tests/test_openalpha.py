import numpy as np
import pandas as pd
import pytest

from openalpha import backtest as bt
from openalpha import operators as op
from openalpha.data import FIELDS, clean
from openalpha.signal import signal


def frame(rows):
    return pd.DataFrame(np.array(rows, dtype=float), index=pd.bdate_range("2020-01-01", periods=len(rows)))


@pytest.fixture
def market():
    g = np.random.default_rng(0)
    days, n = 260, 40
    names = [f"S{i}" for i in range(n)]
    idx = pd.bdate_range("2020-01-01", periods=days)
    close = 50 * np.exp(np.cumsum(g.normal(0, .02, (days, n)), axis=0))
    open_ = close * np.exp(g.normal(0, .005, (days, n)))
    t = lambda x: pd.DataFrame(x, index=idx, columns=names)  # noqa: E731
    bars = {"Open": t(open_), "Close": t(close), "Adj Close": t(close * .9), "Volume": t(np.exp(g.normal(13, .5, (days, n)))),
            "High": t(np.maximum(open_, close) * 1.004), "Low": t(np.minimum(open_, close) * .996)}
    members = pd.DataFrame({"subindustry": [f"G{i % 5}" for i in range(n)], "since": pd.NaT}, index=names)
    members["since"] = pd.to_datetime(members["since"])
    return bars, members


def test_operators_by_hand():
    x = frame([[1], [3], [2], [5]])
    assert op.ts_rank(x, 3)[0].tolist()[1:] == [1.0, 0.5, 1.0]
    assert op.ts_decay_linear(x, 2)[0].tolist() == pytest.approx([2 / 3, 7 / 3, 7 / 3, 4])
    assert op.hold_when(x > 2, x)[0].tolist()[1:] == [3, 3, 5]
    assert op.rank(frame([[10, 30, 20, np.nan]])).iloc[0].tolist()[:3] == [0, 1, .5]
    g = pd.Series(["a", "a", "b", "b", "c"])
    y = frame([[1, 2, 9, 7, 4]])
    assert op.group_rank(y, g).iloc[0].tolist() == [0, 1, 1, 0, .5]
    assert op.group_demean(y, g).iloc[0].tolist() == [-.5, .5, 1, -1, 0]


def test_nothing_uses_the_future(market):
    """Change everything after a day: weights up to that day must not move."""
    bars, members = market
    before = bt.to_weights(signal(clean(bars, members)), members["subindustry"])
    cut = 200
    changed = {k: v.copy() for k, v in bars.items()}
    for k in FIELDS:
        changed[k].iloc[cut:] = changed[k].iloc[cut:] * (3.0 if k != "Volume" else 0.2)
    after = bt.to_weights(signal(clean(changed, members)), members["subindustry"])
    pd.testing.assert_frame_equal(before.iloc[:cut], after.iloc[:cut])
    assert not np.allclose(before.iloc[cut:], after.iloc[cut:])


def test_weights_are_neutral_and_sized(market):
    bars, members = market
    w = bt.to_weights(signal(clean(bars, members)), members["subindustry"], max_weight=1).iloc[150:]
    assert np.allclose(w.abs().sum(axis=1), 1)
    assert np.allclose(w.T.groupby(members["subindustry"]).sum(), 0)


def test_profit_is_earned_after_the_decision(market):
    """Know tomorrow's open-to-open move and you profit; the same knowledge a day late earns nothing
    (a little less than nothing here: the made-up opens bounce around the close)."""
    bars, members = market
    m = clean(bars, members)
    move = m.open.shift(-2) / m.open.shift(-1) - 1
    perfect = bt.run(bt.to_weights(move, members["subindustry"], 1), m).gross
    late = bt.run(bt.to_weights(move.shift(1), members["subindustry"], 1), m).gross
    assert bt.sharpe(perfect) > 30 and bt.sharpe(late) < 1


def test_costs_and_turnover():
    w = pd.DataFrame([[.5, -.5], [-.5, .5]], index=pd.bdate_range("2020-01-01", periods=2))
    r = bt.Result(pd.Series([0.01, 0.01]), w.diff().abs().sum(axis=1).reset_index(drop=True), pd.Series([2, 2]))
    assert r.turnover.tolist() == [0, 2]
    assert r.net(10).tolist() == pytest.approx([.01, .008]) and r.break_even_bps() == pytest.approx(100)


def test_stocks_are_not_traded_before_joining_and_bad_bars_go(market):
    bars, members = market
    day = bars["Close"].index[100]
    members.loc["S1", "since"] = day
    bars["High"].iloc[50, 2] = bars["Close"].iloc[50, 2] / 2           # a high below the close
    m = clean(bars, members)
    assert not m.tradable["S1"].iloc[:100].any() and m.tradable["S1"].iloc[100:].all()
    assert np.isnan(m.close.iloc[50, 2]) and not m.tradable.iloc[50, 2]
    assert signal(m)["S1"].iloc[:100].isna().all()
