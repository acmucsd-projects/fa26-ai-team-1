# Modeling: price-only baseline (A) and tercile long-short backtest (B)

Inputs: `data_collection/data/labels_8k_202.csv` and the CRSP price cache in `data_collection/data/raw/crsp/`
(written by `build_labels.py`). Nothing here needs WRDS except the one-time market-cap download.

## Files
- `src/features.py` - pre-event features (only data up to the close of day t).
- `src/metrics.py` - AUC, accuracy, IC (Spearman of prediction vs abnormal return) with bootstrap CIs.
- `src/backtest.py` - tercile sides from previous-quarter breakpoints, daily position returns,
  calendar-time long-short, event-level stats, Sharpe, and `sharpe_diff_test` (Ledoit-Wolf hook).
- `src/data.py` - paths and the cached CRSP prices from `data_collection/`.
- `scripts/build_features.py` - labels -> `data/features_8k_202.csv`.
- `scripts/run_baseline.py` - logistic regression and XGBoost per target -> `data/predictions_baseline.csv`.
- `scripts/run_backtest.py` - backtest one signal column on one split, over a cost grid.
- `tests/test_backtest.py` - 3 tests.

## Run
    pip install scikit-learn scipy xgboost
    python scripts/build_features.py --wrds-user YOUR_WRDS_USER
    python scripts/run_baseline.py                 (validation 2022 only)
    python scripts/run_baseline.py --test          (scores 2023-2024: run once)
    python scripts/run_backtest.py --signal logit_day1 --split val
    python -m pytest -q tests

## Features (all known at the close of day t; windows are design choices)
| feature | definition |
|---|---|
| `mom_1m` | ln(C_t / C_{t-21}) (short-term reversal, Jegadeesh 1990) |
| `mom_12_1` | ln(C_{t-21} / C_{t-252}) (12-1 momentum, Jegadeesh & Titman 1993) |
| `vol_60` | std of daily log returns over the 60 days ending at t |
| `beta` | market-model beta from the labels (250 returns ending t-10) |
| `prev_ar_overnight/day1/drift` | same firm's latest earlier event whose t+5 close is on or before day t |
| `pre_market` | 1 if released before the open |
| `log_mcap` | ln(CRSP `dlycap` on day t) |

Year is left out on purpose: with a time split the test years are outside the training range.

Used by the model since 2026-12-05 (only features with a literature source): `mom_1m`, `mom_12_1`,
`prev_ar_*`, `log_mcap`. `vol_60`, `beta`, `pre_market` stay in the csv but are not used.


## Baseline design
- Targets: sign of `ar_overnight`, `ar_day1`, `ar_drift` (1 if > 0).
- Split: train 2015-2021, validate 2022, test 2023-2024. Hyperparameters picked by validation AUC
  (grids in `run_baseline.py`); with `--test` the chosen model is refit on 2015-2022.
- Logistic regression: median imputation + standardization fit on training rows. XGBoost uses NaN as is.
- CIs: 2000 iid bootstrap draws over events (assumption: abnormal returns are independent across events).
- The validation scores are optimistic: the best of each grid is chosen on the same year.

## Backtest design
- Sides: group events by calendar quarter of t1; tercile breakpoints come from the previous quarter's
  signal values (Bernard & Thomas 1989 do this with SUE deciles), so there is no look-ahead.
  A quarter with no signal in the previous quarter is not traded (2022Q1 on the validation split).
- Trade: enter at the open of t1; exit at the close of t1 (`day1`) or of t+5 (`t5`). Overnight
  (C_t -> O_{t+1}) is not tradeable and is reported at event level only as a reference.
- Returns: raw (`ret`) or beta-hedged with SPY (`ar` = r - beta * r_SPY, daily simple returns).
- Calendar-time daily series (Fama 1998; Mitchell & Stafford 2000), two weightings:
  `equal` = equal weight inside each leg (one open position = whole leg); `sum` = fixed size per position.
  They can disagree a lot when few events are open per day (most days have 0-2 open positions).
  Main weighting: `sum` (chosen 2026-12-05; matches the per-trade mean). `equal` is still printed for reference.
- Costs: one-way bp, charged at entry and exit; default grid 0/5/10/20 (design choice). Reference:
  Frazzini, Israel & Moskowitz (2018) report about 9 bp average market impact for large-cap trades.
- Sharpe: annualized with sqrt(252), on all trading days of the traded quarters, including empty days.
- `sharpe_diff_test`: Ledoit & Wolf (2008) delta-method test with a Newey-West kernel (simplified:
  the paper uses a prewhitened Parzen kernel and also a block bootstrap).

## Results (test 2023-2024 scored once on 2026-12-05; models refit on 2015-2022)
Classification, 533 test events, 95% bootstrap CIs:

| target | logit AUC | XGB AUC | logit IC | XGB IC |
|---|---|---|---|---|
| overnight | 0.484 [0.436, 0.532] | 0.478 [0.431, 0.529] | -0.026 [-0.109, 0.057] | -0.034 [-0.121, 0.058] |
| day1 | 0.523 [0.476, 0.572] | 0.497 [0.449, 0.546] | 0.030 [-0.055, 0.114] | 0.024 [-0.062, 0.108] |
| drift | 0.517 [0.465, 0.567] | 0.498 [0.445, 0.545] | 0.069 [-0.022, 0.152] | 0.006 [-0.083, 0.090] |

Every CI includes 0.5 (AUC) and 0 (IC): pre-event prices carry no detectable signal for the sign of
any segment. Backtest (350-377 trades per signal, 495-499 trading days): no event-level t-stat
above 1.1 at zero cost; the best gross beta-hedged Sharpe (`sum` weighting) is 0.66 (logit_drift, t5
exit), 0.41 at 5 bp, and every day1/t5 signal is near or below zero at 10 bp one-way.

### Second test evaluation (2026-12-05, 6 features)
The test years were scored a second time after dropping `vol_60`, `beta`, `pre_market` (a change
made for lack of a literature source, not in response to the first test results, which were null).
Report both evaluations.

| target | logit AUC | XGB AUC | logit IC | XGB IC |
|---|---|---|---|---|
| overnight | 0.501 [0.453, 0.553] | 0.485 [0.436, 0.535] | -0.014 [-0.100, 0.074] | -0.004 [-0.098, 0.086] |
| day1 | 0.521 [0.474, 0.569] | 0.499 [0.447, 0.547] | 0.025 [-0.058, 0.111] | -0.006 [-0.092, 0.076] |
| drift | 0.511 [0.462, 0.562] | 0.484 [0.435, 0.531] | 0.012 [-0.077, 0.099] | 0.018 [-0.069, 0.100] |

Still null. Backtest (beta-hedged, `sum` weighting): no event-level |t| above 1.9 at zero cost;
best gross Sharpe 0.44 (xgb_drift, day1 exit), about 0.1 or below at 5 bp one-way.
