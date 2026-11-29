"""Daily prices from CRSP (WRDS), flat file format 2.0 (CIZ), cached as one CSV per PERMNO.

Tables (WRDS PostgreSQL): crsp.dsf_v2 (daily stock file), crsp.stksecurityinfohist (ticker history),
crsp.dsp500list_v2 (daily S&P 500 membership). Legacy SIZ tables (crsp.dsf) stopped at Dec 2024 data,
so they cannot cover t+5 of late-2024 events.

Adjustment: CRSP prices are not adjusted. To get one total-return-consistent series (like
yfinance auto_adjust=True), close_adj is the cumulative product of (1 + dlyret), and
open_adj = close_adj * dlyopen / dlyclose (same-day ratio, so no split/dividend issue inside a day).
ASSUMPTION: dlyret is computed from dlyprc; on days where dlyprc is not the closing trade
(e.g. a bid/ask average) this is slightly inconsistent with dlyclose.
"""
from pathlib import Path

import numpy as np
import pandas as pd


def connect(username=None):
    """Open a WRDS connection (asks for the password the first time, then uses ~/.pgpass)."""
    import wrds  # imported here so tests do not need it
    return wrds.Connection(wrds_username=username)


def find_permno(db, ticker, asof):
    """PERMNO of the security that had this ticker on date asof (tickers get reused)."""
    q = ("SELECT DISTINCT permno FROM crsp.stksecurityinfohist "
         "WHERE ticker = %(t)s AND secinfostartdt <= %(d)s AND secinfoenddt >= %(d)s")
    rows = db.raw_sql(q, params={"t": ticker, "d": asof})
    if len(rows) != 1:
        raise ValueError(f"{ticker} on {asof}: expected 1 permno, got {list(rows['permno'])}")
    return int(rows["permno"].iloc[0])


def crsp_to_prices(raw):
    """raw: DataFrame with dlycaldt, dlyopen, dlyclose, dlyret -> DataFrame(open, close) by date."""
    raw = raw.sort_values("dlycaldt")
    raw = raw[raw["dlyret"].notna().cummax()]  # drop leading rows without a return (e.g. first day)
    # skipna=False: a missing return in the middle makes every later close NaN instead of silently
    # treating that day as 0%; those events then get NaN labels.
    close = np.exp(np.log1p(raw["dlyret"].astype(float)).cumsum(skipna=False))
    px = pd.DataFrame({"open": close * raw["dlyopen"] / raw["dlyclose"], "close": close})
    px.index = pd.DatetimeIndex(pd.to_datetime(raw["dlycaldt"]), name="date")
    return px


def load_prices(db, permno, start, end, cache_dir="data/raw/crsp"):
    """DataFrame indexed by date with columns open, close (adjusted). Raw CRSP rows are cached."""
    path = Path(cache_dir) / f"{int(permno)}.csv"
    if path.exists():
        raw = pd.read_csv(path)
    else:
        q = ("SELECT dlycaldt, dlyopen, dlyclose, dlyret FROM crsp.dsf_v2 "
             "WHERE permno = %(p)s AND dlycaldt BETWEEN %(s)s AND %(e)s")
        raw = db.raw_sql(q, params={"p": int(permno), "s": start, "e": end})
        path.parent.mkdir(parents=True, exist_ok=True)
        raw.to_csv(path, index=False)
    return crsp_to_prices(raw)


def sp500_members(db):
    """Every S&P 500 membership spell in CRSP: permno, mbrstartdt, mbrenddt.
    CRSP updates this table once a year; members still in the index carry the last update date
    as mbrenddt. GICS sector is NOT in CRSP, so the IT filter needs another source."""
    return db.raw_sql("SELECT permno, mbrstartdt, mbrenddt FROM crsp.dsp500list_v2")
