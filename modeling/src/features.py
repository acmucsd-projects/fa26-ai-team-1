"""Price-only features for each event, using only data up to the close of day t
(t = last close before the release is public, t+1 = first tradeable day `t1`).

ASSUMPTIONS (design choices; windows are in trading days):
  - MOM_SHORT = 21: last-month return, t-21 -> t (short-term reversal, Jegadeesh 1990).
  - MOM_LONG = 252, skip MOM_SHORT: 12-1 momentum, t-252 -> t-21 (Jegadeesh & Titman 1993).
  - VOL_DAYS = 60: std of daily close-to-close log returns ending at day t.
  - prev_ar_*: abnormal returns of the same firm's most recent earlier event whose t+5 close
    is on or before day t of this event (so it is fully known); NaN if there is none.
"""
import numpy as np
import pandas as pd

MOM_SHORT = 21
MOM_LONG = 252
VOL_DAYS = 60
HORIZON = 5  # drift ends at C_{t+5}, same as data_collection/src/returns.py

# Model inputs (Charles, 2026-12-05): only features with a literature source.
#   mom_1m: Jegadeesh (1990); mom_12_1: Jegadeesh & Titman (1993);
#   prev_ar_*: PEAD literature (Bernard & Thomas 1989, 1990); log_mcap: size, Banz (1981).
# vol_60, beta and pre_market are still written to the features csv but not used.
FEATURES = ["mom_1m", "mom_12_1", "prev_ar_overnight", "prev_ar_day1", "prev_ar_drift", "log_mcap"]


def price_features(close, t1):
    """Momentum and volatility from a Series of adjusted closes (indexed by trading date)."""
    out = {"mom_1m": np.nan, "mom_12_1": np.nan, "vol_60": np.nan}
    if t1 not in close.index:
        return out
    t = close.index.get_loc(t1) - 1  # position of day t
    logc = np.log(close)
    if t - MOM_SHORT >= 0:
        out["mom_1m"] = logc.iloc[t] - logc.iloc[t - MOM_SHORT]
    if t - MOM_LONG >= 0:
        out["mom_12_1"] = logc.iloc[t - MOM_SHORT] - logc.iloc[t - MOM_LONG]
    if t - VOL_DAYS >= 0:
        out["vol_60"] = logc.iloc[t - VOL_DAYS:t + 1].diff().std()
    return out


def prev_event_features(labels, trading_days):
    """prev_ar_* for every row of labels (needs ticker, t1, ar_overnight, ar_day1, ar_drift)."""
    pos = pd.Series(np.arange(len(trading_days)), index=trading_days)
    lab = labels.assign(p1=labels["t1"].map(pos)).sort_values(["ticker", "p1"])
    cols = ["ar_overnight", "ar_day1", "ar_drift"]
    out = pd.DataFrame(np.nan, index=lab.index, columns=["prev_" + c for c in cols])
    for _, g in lab.groupby("ticker"):
        for i, row in g.iterrows():
            # earlier event is known if its t+5 (p1 + HORIZON - 1) <= this event's day t (p1 - 1)
            known = g[(g["p1"] + HORIZON - 1 <= row["p1"] - 1) & g["ar_drift"].notna()]
            if len(known):
                out.loc[i] = known.iloc[-1][cols].to_numpy(dtype=float)
    return out
