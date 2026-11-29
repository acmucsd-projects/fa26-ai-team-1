import numpy as np
import pandas as pd
import pytest

from src import returns
from src.edgar import first_trade_date
from src.returns import estimate_beta, event_labels, segment_returns


def make_prices(n=300, beta=2.0, seed=0):
    """Synthetic market and stock where stock log return = beta * market log return exactly."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2020-01-01", periods=n)
    m_ret = rng.normal(0, 0.01, n)
    m_close = 100 * np.exp(np.cumsum(m_ret))
    s_close = 50 * np.exp(np.cumsum(beta * m_ret))
    gap = rng.normal(0, 0.005, n)  # overnight part of each day's move
    m_open = np.r_[100, m_close[:-1]] * np.exp(gap)
    s_open = np.r_[50, s_close[:-1]] * np.exp(beta * gap)
    mkt = pd.DataFrame({"open": m_open, "close": m_close}, index=days)
    stk = pd.DataFrame({"open": s_open, "close": s_close}, index=days)
    return stk, mkt


def test_segments_match_formulas_and_sum_to_total():
    stk, _ = make_prices()
    t1 = stk.index[280]
    r = segment_returns(stk, t1)
    c = stk["close"]
    assert r["overnight"] == pytest.approx(np.log(stk["open"].iloc[280] / c.iloc[279]))
    assert r["drift"] == pytest.approx(np.log(c.iloc[284] / c.iloc[280]))  # C_{t+5} / C_{t+1}
    assert r["total"] == pytest.approx(np.log(c.iloc[284] / c.iloc[279]))
    assert r["overnight"] + r["day1"] + r["drift"] == pytest.approx(r["total"])


def test_beta_recovered_and_abnormal_return_zero():
    stk, mkt = make_prices(beta=2.0)
    lab = event_labels(stk, mkt, stk.index[280])
    assert lab["beta"] == pytest.approx(2.0)
    for s in returns.SEGMENTS:
        assert lab[f"ar_{s}"] == pytest.approx(0.0, abs=1e-12)


def test_short_history_or_missing_day_gives_nan():
    stk, mkt = make_prices()
    # Not enough history for EST_DAYS + EST_GAP before t+1.
    assert np.isnan(estimate_beta(stk["close"], mkt["close"], stk.index[100])[1])
    # Too close to the end of the data for t+5.
    assert segment_returns(stk, stk.index[-2]) is None
    # Stock has no prices at all (e.g. delisted ticker with no data source).
    empty = stk.iloc[0:0]
    assert np.isnan(event_labels(empty, mkt, stk.index[280])["ar_total"])


def test_after_close_and_pre_market_pick_the_right_close():
    stk, mkt = make_prices()
    days = stk.index
    et = lambda d, hm: pd.Timestamp(f"{d.date()} {hm}", tz="America/New_York")
    d = days[280]
    # after_close on day d: t = d, t+1 = next trading day
    assert first_trade_date(et(d, "16:30"), days) == days[281]
    # pre_market on day d: t+1 = d itself, so C_t is the close of the day before
    t1 = first_trade_date(et(d, "07:00"), days)
    assert t1 == d
    r = segment_returns(stk, t1)
    assert r["overnight"] == pytest.approx(np.log(stk["open"].iloc[280] / stk["close"].iloc[279]))


def test_beta_window_edges():
    """Window = EST_DAYS returns, last one on day t - EST_GAP. Break the stock/market link
    just outside both edges: beta must stay exactly 2."""
    stk, mkt = make_prices(beta=2.0)
    i = 280                                    # position of t+1; day t is i - 1
    last = i - 1 - returns.EST_GAP             # last return in the window
    first = last - returns.EST_DAYS + 1        # first return in the window
    for k in (last + 1, first - 1):            # a jump in the stock only, on the return of day k
        stk.iloc[k:, stk.columns.get_loc("close")] *= 1.05
    assert estimate_beta(stk["close"], mkt["close"], stk.index[i])[1] == pytest.approx(2.0)
    stk.iloc[last:, stk.columns.get_loc("close")] *= 1.05  # now inside the window
    assert estimate_beta(stk["close"], mkt["close"], stk.index[i])[1] != pytest.approx(2.0)


def test_real_aapl_august_2024_segments():
    """AAPL Q3 FY24 release, 2024-08-01 16:30 ET (after_close). Adjusted prices from Yahoo,
    rounded to cents (pulled 2026-11-29). t = 08-01, t+1 = 08-02, t+5 = 08-08."""
    days = pd.to_datetime(["2024-07-31", "2024-08-01", "2024-08-02", "2024-08-05",
                           "2024-08-06", "2024-08-07", "2024-08-08"])
    aapl = pd.DataFrame({"open": [219.18, 222.08, 216.92, 197.06, 203.21, 204.79, 210.94],
                         "close": [219.82, 216.13, 217.62, 207.14, 205.12, 207.68, 211.14]}, index=days)
    t1 = first_trade_date(pd.Timestamp("2024-08-01 16:30:26", tz="America/New_York"), days)
    assert t1 == pd.Timestamp("2024-08-02")
    r = segment_returns(aapl, t1)
    assert r["overnight"] == pytest.approx(np.log(216.92 / 216.13))
    assert r["day1"] == pytest.approx(np.log(217.62 / 216.92))
    assert r["drift"] == pytest.approx(np.log(211.14 / 217.62))


def test_crsp_to_prices_uses_total_return_and_same_day_open_ratio():
    from src.prices import crsp_to_prices
    # Day 2 is a 2-for-1 split: raw close halves but dlyret is +1%, so adjusted close must rise 1%.
    raw = pd.DataFrame({"dlycaldt": ["2024-01-02", "2024-01-03", "2024-01-04"],
                        "dlyopen": [99.0, 50.0, 51.0], "dlyclose": [100.0, 50.5, 50.0],
                        "dlyret": [np.nan, 0.01, -0.00990099]})
    px = crsp_to_prices(raw)
    assert list(px.index) == list(pd.to_datetime(["2024-01-03", "2024-01-04"]))  # leading NaN dropped
    assert px["close"].iloc[1] / px["close"].iloc[0] == pytest.approx(1 - 0.00990099)
    assert px["open"].iloc[0] / px["close"].iloc[0] == pytest.approx(50.0 / 50.5)
    # A missing return in the middle makes later closes NaN instead of a silent 0%.
    raw.loc[1, "dlyret"] = np.nan
    raw.loc[0, "dlyret"] = 0.0
    assert px.shape[0] == 2 and crsp_to_prices(raw)["close"].iloc[1:].isna().all()


def test_find_permno_common_stock_filter():
    from src.prices import find_permno

    class FakeDB:
        def raw_sql(self, q, params):
            self.q = q
            return pd.DataFrame({"permno": [14593]})

    db = FakeDB()
    assert find_permno(db, "AAPL", "2015-01-27") == 14593
    assert "sharetype = 'NS'" in db.q and "securitysubtype = 'COM'" in db.q
    find_permno(db, "SPY", "2013-01-02", common_only=False)
    assert "sharetype" not in db.q
