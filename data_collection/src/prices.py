"""Daily prices from CRSP (WRDS), flat file format 2.0 (CIZ), cached as one CSV per PERMNO.

Tables (WRDS PostgreSQL, names and fields checked in the WRDS data dictionary 2026-11-29):
crsp_a_stock.dsf_v2 (daily stock file), crsp_a_stock.stksecurityinfohist (ticker/share type history).
Legacy SIZ tables (crsp_a_stock.dsf) stopped at Dec 2024 data,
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


# US common stocks in CIZ terms (same as legacy share code 10/11 on NYSE/AMEX/NASDAQ), following
# Tidy Finance, "WRDS, CRSP, and Compustat". Not used for the market ETF (SPY is not common stock).
COMMON_STOCK = ("AND sharetype = 'NS' AND securitytype = 'EQTY' AND securitysubtype = 'COM' "
                "AND primaryexch IN ('N', 'A', 'Q') ")


def find_permno(db, ticker, asof, common_only=True):
    """PERMNO of the security that had this ticker on date asof (tickers get reused).
    common_only=True keeps only US common stocks, so a reused ticker cannot match an ETF or a unit."""
    q = ("SELECT DISTINCT permno FROM crsp_a_stock.stksecurityinfohist "
         "WHERE ticker = %(t)s AND secinfostartdt <= %(d)s AND secinfoenddt >= %(d)s "
         + (COMMON_STOCK if common_only else ""))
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
        q = ("SELECT dlycaldt, dlyopen, dlyclose, dlyret FROM crsp_a_stock.dsf_v2 "
             "WHERE permno = %(p)s AND dlycaldt BETWEEN %(s)s AND %(e)s")
        raw = db.raw_sql(q, params={"p": int(permno), "s": start, "e": end})
        path.parent.mkdir(parents=True, exist_ok=True)
        raw.to_csv(path, index=False)
    return crsp_to_prices(raw)
