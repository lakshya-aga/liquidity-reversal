import numpy as np
import pandas as pd
import pytest

from openalpha import backtest as bt
from openalpha import operators as op
from openalpha.data import FIELDS, clean
from openalpha.signal import components, signal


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


def test_factor_removal_is_clean_and_uses_only_the_past(market):
    from openalpha.experiments import remove_factors

    bars, members = market
    m = clean(bars, members)
    w = bt.to_weights(signal(m), members["subindustry"], 1)
    out = remove_factors(w, m, count=3, lookback=100, refit=20)
    pd.testing.assert_frame_equal(out.iloc[:100], w.iloc[:100])                 # nothing to estimate from yet
    past = m.returns.where(m.tradable).fillna(0).clip(-.25, .25).iloc[100:200]
    past = (past - past.mean()).to_numpy()
    f = past.T @ np.linalg.eigh(past @ past.T)[1][:, -3:]
    assert np.abs(out.iloc[200:220].to_numpy() @ (f / np.linalg.norm(f, axis=0))).max() < 1e-10
    changed = {k: v.copy() for k, v in bars.items()}
    for k in ("Open", "High", "Low", "Close", "Adj Close"):
        changed[k].iloc[200:] *= np.linspace(1, 3, changed[k].shape[1])
    m2 = clean(changed, members)
    pd.testing.assert_frame_equal(out.iloc[:200], remove_factors(w, m2, count=3, lookback=100, refit=20).iloc[:200])


def test_books_and_holding():
    from openalpha.experiments import hold, tail_book

    x = frame([list(range(50)), [np.nan] * 45 + list(range(5))])
    b = tail_book(x, 0.1)
    assert (b[0] > 0).sum() == 5 and (b[0] < 0).sum() == 5 and np.abs(b[0]).sum() == pytest.approx(1)
    assert not b[1].any()                                                       # too few stocks that day
    kept = hold(np.array([[1.0], [0], [0], [0]]), 3)
    assert kept[:, 0].tolist() == pytest.approx([1 / 3, 1 / 3, 1 / 3, 0])


def test_variants_do_not_see_the_split(market):
    """The first period's results must not depend on what happens after it."""
    from openalpha.experiments import variants

    bars, members = market
    members["index"] = "S&P 600"
    split = bars["Close"].index[200]
    a, _ = variants(clean(bars, members), split=str(split.date()), start="2020-01-01")
    changed = {k: v.copy() for k, v in bars.items()}
    for k in ("Open", "High", "Low", "Close", "Adj Close"):
        changed[k].iloc[203:] *= np.linspace(1, 3, changed[k].shape[1])
    b, _ = variants(clean(changed, members), split=str(split.date()), start="2020-01-01")
    assert len(a) == 288 and a["first"].notna().any()
    pd.testing.assert_series_equal(a["first"], b["first"])


SMALL = {"vol_days": (20,), "busy_level": (0.5,), "shock_days": (100,), "shock_level": (1.3,), "reversal_days": (3, 5),
         "weight_a": (0.5,), "speed": (1.0, 0.25), "companies": ("all",)}


def test_grid_matches_the_ordinary_backtest(market):
    """The fast version must give what the plain one gives, costs included."""
    from openalpha.experiments import ASSUMED_COST
    from openalpha.gridsearch import part_a, part_b, search

    bars, members = market
    members["index"] = "S&P 400"
    m = clean(bars, members)
    pd.testing.assert_frame_equal(part_a(m, 20, .5), components(m)["A"])
    pd.testing.assert_frame_equal(part_b(m, 100, 1.3, 3), components(m)["B"])
    table, profits, dates = search(m, "2020-06-01", SMALL, workers=2)
    assert len(table) == 2 * (2 + 1 + 2)
    row = table.query("weight_a == 0 and reversal_days == 3 and speed == 1").index[0]
    w = bt.to_weights(part_b(m, 100, 1.3, 3), members["subindustry"], 1).loc[dates[0]:]
    r = bt.run(w, m)
    plain = r.net(ASSUMED_COST["S&P 400"])
    assert np.allclose(profits[row], plain.to_numpy(), atol=1e-6)


def test_luck_and_walk_forward():
    from openalpha.gridsearch import luck, sharpes, walk_forward

    g = np.random.default_rng(0)
    dates = pd.bdate_range("2015-01-01", "2020-12-31")
    noise = g.normal(0, .01, (300, len(dates)))
    best = np.nanmax(sharpes(noise))
    assert 0.02 < (luck(noise) >= best).mean() < 0.98                 # noise looks like noise
    real = noise.copy()
    real[7] += .002
    assert (luck(real) >= np.nanmax(sharpes(real))).mean() == 0        # a true effect stands out
    daily, picks = walk_forward(real, dates)
    assert (picks == 7).all() and daily.index[0].year == 2018
    changed = real.copy()
    changed[:, dates.year >= 2019] = g.normal(0, 1, (300, (dates.year >= 2019).sum()))
    assert walk_forward(changed, dates)[1].loc[:2019].equals(picks.loc[:2019])       # picks see only the past
