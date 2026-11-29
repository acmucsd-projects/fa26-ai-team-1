"""Three-segment log returns and market-model abnormal returns around one event.

Day naming (t = last close before the release is public, t+1 = first tradeable open):
    overnight = ln(O_{t+1} / C_t)
    day1      = ln(C_{t+1} / O_{t+1})
    drift     = ln(C_{t+5} / C_{t+1})
    total     = ln(C_{t+5} / C_t) = overnight + day1 + drift

Abnormal return of each segment: AR = r_stock - beta * r_SPY over the same segment.
beta comes from an OLS of daily close-to-close log returns (stock on SPY) in a pre-event window.
ASSUMPTIONS (design choices, not taken from a source; change in config below):
  - EST_DAYS, EST_GAP: window length and gap before day t.
  - alpha is estimated but NOT subtracted, because it is a per-day number and the
    overnight / day1 segments are parts of one day.
  - one close-to-close beta is applied to the overnight and intraday segments as well.
"""
import numpy as np
import pandas as pd

EST_DAYS = 250   # ASSUMPTION: number of daily returns used to estimate beta
EST_GAP = 10     # ASSUMPTION: last return in the window is day t - EST_GAP
HORIZON = 5      # drift ends at C_{t+5}

SEGMENTS = ["overnight", "day1", "drift", "total"]


def segment_returns(px, t1):
    """Log returns of the three segments. px: DataFrame(open, close) by date; t1: first tradeable day.
    Returns a dict, or None if any needed price is missing."""
    if t1 not in px.index:
        return None
    i = px.index.get_loc(t1)
    if i < 1 or i + HORIZON - 1 >= len(px):
        return None
    c_t, o_t1, c_t1 = px["close"].iloc[i - 1], px["open"].iloc[i], px["close"].iloc[i]
    c_t5 = px["close"].iloc[i + HORIZON - 1]  # t+5 is HORIZON-1 rows after t+1
    r = {"overnight": np.log(o_t1 / c_t), "day1": np.log(c_t1 / o_t1), "drift": np.log(c_t5 / c_t1)}
    r["total"] = r["overnight"] + r["day1"] + r["drift"]
    if any(pd.isna(v) for v in r.values()):
        return None
    return r


def estimate_beta(stock_close, mkt_close, t1):
    """OLS alpha, beta on EST_DAYS daily log returns; the last one is the return of day t - EST_GAP.
    Returns (nan, nan) if the stock does not have the full window."""
    both = pd.concat([stock_close, mkt_close], axis=1, keys=["s", "m"]).dropna()
    ret = np.log(both).diff().dropna()
    if t1 not in ret.index:
        return np.nan, np.nan
    pos_t = ret.index.get_loc(t1) - 1  # day t = the trading day before t+1
    end = pos_t - EST_GAP + 1          # exclusive end, so the last return used is day t - EST_GAP
    start = end - EST_DAYS
    if start < 0:
        return np.nan, np.nan
    w = ret.iloc[start:end]
    beta = np.cov(w["s"], w["m"], ddof=1)[0, 1] / np.var(w["m"], ddof=1)
    alpha = w["s"].mean() - beta * w["m"].mean()
    return alpha, beta


def event_labels(stock_px, mkt_px, t1):
    """Raw segment returns, SPY segment returns, beta and abnormal returns for one event."""
    out = {"alpha": np.nan, "beta": np.nan}
    for s in SEGMENTS:
        out[f"r_{s}"] = out[f"m_{s}"] = out[f"ar_{s}"] = np.nan
    r, m = segment_returns(stock_px, t1), segment_returns(mkt_px, t1)
    if r is None or m is None:
        return out
    alpha, beta = estimate_beta(stock_px["close"], mkt_px["close"], t1)
    out.update(alpha=alpha, beta=beta)
    for s in SEGMENTS:
        out[f"r_{s}"], out[f"m_{s}"] = r[s], m[s]
        out[f"ar_{s}"] = r[s] - beta * m[s]
    return out
