"""Daily adjusted open/close prices from yfinance, cached as one CSV per ticker.

Team rule: one auto_adjust setting for everyone. Here auto_adjust=True, so Open and Close
are both split- and dividend-adjusted and ratios like Open/prev Close are not broken by splits.
Note (checked 2026-11-29): Yahoo returns no data for delisted tickers (XLNX, CTXS, VMW),
so those rows stay empty until another price source is chosen.
"""
from pathlib import Path

import pandas as pd


def load_prices(ticker, start, end, cache_dir="data/raw/prices"):
    """DataFrame indexed by date with columns open, close. Empty if no data."""
    path = Path(cache_dir) / f"{ticker}.csv"
    if path.exists():
        return pd.read_csv(path, index_col="date", parse_dates=["date"])
    import yfinance as yf  # imported here so tests do not need it
    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if raw.empty:
        return pd.DataFrame(columns=["open", "close"], index=pd.DatetimeIndex([], name="date"))
    raw.columns = raw.columns.get_level_values(0)  # newer yfinance returns a MultiIndex
    px = raw[["Open", "Close"]].rename(columns={"Open": "open", "Close": "close"})
    px.index = pd.DatetimeIndex(px.index).tz_localize(None).normalize()
    px.index.name = "date"
    path.parent.mkdir(parents=True, exist_ok=True)
    px.to_csv(path)
    return px
