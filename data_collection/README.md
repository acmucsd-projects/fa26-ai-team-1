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
- `src/prices.py` - CRSP daily prices from WRDS (`crsp_a_stock.dsf_v2`), adjusted open/close, raw rows cached
  in `data/raw/crsp/`; PERMNO lookup (US common stocks only).
- `src/universe.py` - point-in-time S&P 500 IT spells: CRSP S&P 500 membership x CCM link x Compustat
  historical GICS sector (45) and CIK; `in_spells` keeps events only while the firm is in the universe.
- `scripts/build_universe.py` - writes `data/universe_sp500_it_spells.csv` and `universe_sp500_it.csv`.
- `tests/test_universe.py` - 3 tests (spell filter, CIK parsing, GICS override).
- `scripts/add_permno.py` - adds a `permno` column to the universe csv (run once, check by hand).
- `src/returns.py` - three-segment log returns and market-model abnormal returns vs SPY.
- `scripts/build_labels.py` - events csv -> labels csv (default `data/labels_8k_202_pilot.csv`; pass `--out`).
- Full-universe outputs (2015-2024): `universe_sp500_it.csv`, `data/universe_sp500_it_spells.csv`,
  `data/events_8k_202.csv`, `data/labels_8k_202.csv`.
- `tests/test_returns.py` - 8 tests (synthetic prices, one real AAPL event, CRSP adjustment, PERMNO filter).

## Run
    pip install -r requirements.txt
    set SEC_USER_AGENT=Your Name your_email@ucsd.edu      (PowerShell: $env:SEC_USER_AGENT="...")
    python scripts/collect_events.py --universe universe_pilot.csv
    python scripts/build_universe.py --start 2015-01-01 --end 2024-12-31 --wrds-user YOUR_WRDS_USER
    python scripts/collect_events.py --universe universe_sp500_it.csv --spells data/universe_sp500_it_spells.csv --out data/events_8k_202.csv
    python scripts/build_labels.py --events data/events_8k_202.csv --universe universe_sp500_it.csv --out data/labels_8k_202.csv --wrds-user YOUR_WRDS_USER
    python scripts/add_permno.py --universe universe_pilot.csv      (pilot only; the full universe has permno)
    python scripts/build_labels.py --events data/events_8k_202_pilot.csv --universe universe_pilot.csv
    python -m pytest -q

Pass `--wrds-user`: without it the wrds package suggests the Windows user name. The first connection asks
for the password and Duo, and offers to save `%APPDATA%\postgresql\pgpass.conf` (later runs need no login).

Install on Python 3.14: `wrds` 3.5.0 pins `pandas<2.3`, which has no Python 3.14 wheel, so
`pip install -r requirements.txt` fails. Install its other dependencies by hand and wrds without them:

    pip install pandas requests numpy pytest "psycopg2-binary>=2.9,<2.10" "sqlalchemy>=2,<2.1" "ipython<=9.8.0"
    pip install --no-deps wrds==3.5.0

All queries ran with pandas 3.0.5 (2026-12-01).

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
- 16 pairs of 8-Ks are less than 45 days apart. All 32 were opened (2026-11-29): in 13 pairs the extra
  one is the EARLIER filing (preliminary results / guidance update / CEO change with Item 2.02); in 3 pairs
  it is the later one (AMD 2018-02-27 and XLNX 2018-05-10 ASC 606 recasts, ORCL 2022-07-11 CloudWorld
  press release). All are kept as separate events (decision below).

## Labels (step 2)
Day t = last close before the release is public; t+1 = first tradeable open (from `first_trade_date`).
- overnight = ln(O_{t+1}/C_t), day1 = ln(C_{t+1}/O_{t+1}), drift = ln(C_{t+5}/C_{t+1}); total = sum.
- Columns `r_*` (stock), `m_*` (SPY), `ar_* = r_* - beta * m_*`, plus `alpha`, `beta`.
- beta: OLS of daily close-to-close log returns, stock on SPY, 250 returns ending at day t-10.
- Assumptions (design choices, change in `src/returns.py`): window length 250 and gap 10; alpha is
  estimated but not subtracted (it is per day, and overnight/day1 are parts of one day); the same
  close-to-close beta is used for the overnight and intraday segments.
- Events without full prices (no data, short history, too close to the end) get NaN labels.
- Prices: CRSP, not yfinance. Yahoo has no prices for delisted tickers (XLNX, CTXS, VMW checked
  2026-11-29: "No data found, symbol may be delisted"). CRSP covers them. Legacy SIZ (`crsp.dsf`)
  ended with Dec 2024 data, so the code uses CIZ (`crsp.dsf_v2`).
- Adjusted close = cumulative product of (1 + dlyret); adjusted open = adjusted close * dlyopen / dlyclose.
  A missing dlyret in the middle makes later prices NaN (no silent 0%).

## Decisions (2026-11-28)
1. Extra Item 2.02 8-Ks: keep every one as a separate event (no filtering in code).
2. Universe: S&P 500 membership from CRSP `crsp_a_indexes.dsp500list_v2`; IT = historical GICS sector 45
   from CCM `crsp_a_ccm.comphist` (`hgsector`), which also gives the historical CIK (`hcik`); PERMNO-GVKEY
   via `crsp_a_ccm.ccmxpf_lnkhist` (linktype LU/LC, linkprim P/C, as in Tidy Finance). Table and field
   names checked in the WRDS data dictionary 2026-11-29 (UCSD subscribes to CRSP, Compustat, CCM).
   Notes: comphist history starts 2007-04-14; hgsector is Compustat's company GICS and may differ on some
   days from what S&P uses inside the index; spells are by acceptance date (ET) of the 8-K.
3. Prices: CRSP via WRDS for all firms and SPY; yfinance is not used.
4. 8-K/A amendments: dropped; only the original `8-K` (and its acceptance time) is used.
   1 case in the pilot (CTXS 2017-01-26, amending the 2017-01-25 release).
5. PERMNO lookup keeps US common stocks only (CIZ: sharetype NS, securitytype EQTY, securitysubtype COM,
   primaryexch N/A/Q; same as legacy share code 10/11). SPY is looked up without this filter.

6. GICS lag (2026-12-05): comphist moves GOOGL/META out of sector 45 on 2018-10-13 and V/MA on 2023-04-08,
   about 3 weeks after the real GICS changes. `GICS_LAST_IT_DAY` in `src/universe.py` clips their spells at
   the real last IT day (2018-09-21 and 2023-03-17, after-close effective dates of the 2018 and 2023 GICS
   changes). No earnings 8-K fell inside the extra 3 weeks, so the event count did not change.
7. Intraday releases (9:30-16:00 ET) are dropped in `collect_events.py` (73 events in the full run).
8. SMCI: CRSP has no dlyret from 2019-03-08 (Nasdaq delisting), so its 3 events in 2024 get NaN labels.
   Left as is.
9. `build_labels.py` dedupes the universe by ticker before mapping to PERMNO: the universe has one row per
   (permno, cik), so a firm that changed CIK repeats its ticker (AVGO 3 rows; GOOGL, XRX, DXC 2). Each
   ticker maps to one PERMNO.

## First full run (2026-12-01, rerun 2026-12-05)
- Universe: 1422 spell rows (comphist has one row per weekly snapshot; 122 after merging adjacent rows),
  115 PERMNOs, 120 (permno, cik) pairs, 0 missing CIK. 4 PERMNOs have 2+ CIKs (XRX, DXC, GOOGL, AVGO),
  all corporate reorganizations.
- AAPL, MSFT, NVDA present throughout; XLNX to 2022-02-14, CTXS to 2022-09-30.
- VMW is not in the universe: it has no row in `dsp500list_v2` (never an S&P 500 member).
- GOOG (class C, PERMNO 14542) is excluded: its CCM link is linkprim J. It shares Alphabet's CIK, so no
  8-K is lost; prices use GOOGL.
- Events: 4377 Item 2.02 8-Ks, 2886 inside IT spells, 2813 after dropping intraday
  (2092 after_close, 721 pre_market), 113 tickers.
- Labels: 2813 rows, 2794 with `ar_total`. NaN: PYPL 5, HPE 5, CSRA 3, VNT 3 (new listings, short beta
  history; `r_*` present) and SMCI 3 (see decision 8).
