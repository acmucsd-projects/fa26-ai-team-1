# Data collection: earnings-release timestamps (step 1) and labels (step 2)

Goal: one row per earnings release (8-K with Item 2.02), with the exact acceptance time in US/Eastern
and the session (pre_market / intraday / after_close). This feeds the event timing rules and the
three-segment labels (overnight, day1, drift).

## Files
- `src/edgar.py` - download submissions JSON (cached raw in `data/raw/edgar/`), filter 8-K Item 2.02,
  convert time to US/Eastern, classify session, map to first tradeable open using price-data trading days.
- `scripts/collect_events.py` - `universe.csv` -> `data/events_8k_202.csv`.
- `universe_pilot.csv` - 8 pilot firms keyed by CIK (3 delisted on purpose).
- `tests/test_edgar.py` - 3 tests, using real AAPL rows.
- `data/events_8k_202_pilot.csv` - pilot output, 2015-2024, 309 events.
- `src/prices.py` - yfinance daily adjusted open/close (`auto_adjust=True`), cached in `data/raw/prices/`.
- `src/returns.py` - three-segment log returns and market-model abnormal returns vs SPY.
- `scripts/build_labels.py` - events csv -> `data/labels_8k_202_pilot.csv`.
- `tests/test_returns.py` - 6 tests (synthetic prices + one real AAPL event).

## Run
    pip install -r requirements.txt
    set SEC_USER_AGENT=Your Name your_email@ucsd.edu      (PowerShell: $env:SEC_USER_AGENT="...")
    python scripts/collect_events.py --universe universe_pilot.csv
    python scripts/build_labels.py --events data/events_8k_202_pilot.csv
    python -m pytest -q

## Verified facts (checked 2026-11-20)
- `acceptanceDateTime` in the submissions JSON is real UTC, not Eastern. AAPL 0000320193-24-000080:
  JSON `2024-08-01T20:30:26Z`, filing header `ACCEPTANCE-DATETIME 20240801163026` (Eastern).
  Apple's winter releases show 21:30Z, so DST is applied, which confirms UTC.
- `items` is filled for 8-Ks back to at least 2011 (AAPL, XLNX checked).
- Delisted firms (XLNX, CTXS, VMW) have an empty ticker list at SEC, so the universe must be keyed by CIK,
  not looked up from `company_tickers.json`.
- Older filings live in extra pages (`filings.files`); the code reads them too.

## Pilot results (8 firms, 2015-2024)
- 309 events: 295 after_close, 14 pre_market, 0 intraday.
- CTXS moved to pre-market releases in 2019-2021; AMD, NVDA, VMW have a few pre-market ones.
- 16 events come less than 45 days after the previous one for the same firm. These are probably
  pre-announcements or 8-Ks that attach Item 2.02 to other news (not opened yet). Open question below.

## Labels (step 2)
Day t = last close before the release is public; t+1 = first tradeable open (from `first_trade_date`).
- overnight = ln(O_{t+1}/C_t), day1 = ln(C_{t+1}/O_{t+1}), drift = ln(C_{t+5}/C_{t+1}); total = sum.
- Columns `r_*` (stock), `m_*` (SPY), `ar_* = r_* - beta * m_*`, plus `alpha`, `beta`.
- beta: OLS of daily close-to-close log returns, stock on SPY, 250 returns ending at day t-10.
- Assumptions (design choices, change in `src/returns.py`): window length 250 and gap 10; alpha is
  estimated but not subtracted (it is per day, and overnight/day1 are parts of one day); the same
  close-to-close beta is used for the overnight and intraday segments.
- Events without full prices (no data, short history, too close to the end) get NaN labels.
- Yahoo has no prices for delisted tickers (XLNX, CTXS, VMW checked 2026-11-29: "No data found,
  symbol may be delisted"), so those 102 pilot events have NaN labels until another source is chosen.

## Open choices (not decided here)
1. What to do with extra Item 2.02 8-Ks (pre-announcements): keep as separate events, drop them,
   or keep only the one closest to the 10-Q/10-K for that quarter.
2. Point-in-time S&P 500 IT membership list: source not chosen yet. `universe_pilot.csv` is only a pilot.
3. 8-K/A amendments are dropped (only original `8-K` is kept).
4. Price source for delisted firms (yfinance has none).
