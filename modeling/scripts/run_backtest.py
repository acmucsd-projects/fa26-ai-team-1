"""Backtest one signal column with the tercile long-short in src/backtest.py.

Usage: python scripts/run_backtest.py --signal xgb_day1 --split val
The signal csv needs accession and the signal column (e.g. data/predictions_baseline.csv);
any other signal (an LLM score later) works the same way.
Costs are one-way, in bp. Default grid 0/5/10/20 is a design choice; as a reference point,
Frazzini, Israel & Moskowitz (2018, "Trading Costs") report about 9 bp average market impact for
large-cap trades of a large institution (normal days, not earnings days).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.backtest import HOLD, assign_sides, calendar_time, daily_paths, event_stats, sharpe  # noqa: E402
from src.data import MODELING, SPY_PERMNO, cached_prices  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--features", default=str(MODELING / "data" / "features_8k_202.csv"))
p.add_argument("--signals", default=str(MODELING / "data" / "predictions_baseline.csv"))
p.add_argument("--signal", required=True)
p.add_argument("--split", default="val", help="rows of the signals csv with this split value")
p.add_argument("--costs", default="0,5,10,20")
args = p.parse_args()

ev = pd.read_csv(args.features, parse_dates=["t1"])
sig = pd.read_csv(args.signals)
# all out-of-sample rows are kept for breakpoints (e.g. 2022Q4 val sets 2023Q1), but only
# events of --split are traded
sig = sig[["accession", "split", args.signal]].dropna()
ev = ev.merge(sig, on="accession", how="inner").dropna(subset=["beta", "ar_total"])
ev = ev.sort_values("t1").reset_index(drop=True)
side = assign_sides(ev, args.signal).where(ev["split"] == args.split, 0)

mkt = cached_prices(SPY_PERMNO)
prices = {pn: cached_prices(pn) for pn in ev["permno"].unique()}
traded_q = ev.loc[side != 0, "t1"].dt.to_period("Q")
start = traded_q.min().start_time
print(f"{args.signal} on {args.split}: {len(ev)} events, {(side == 1).sum()} long, "
      f"{(side == -1).sum()} short, traded quarters {traded_q.min()}..{traded_q.max()}")

rows = []
# overnight: not tradeable, reference only (gross, event level)
for col in ["r", "ar"]:
    st = event_stats(ev, side, ev[f"{col}_overnight"])
    rows.append({"exit": "overnight (ref)", "returns": col, "cost_bp": 0, **st})
for exit_, hold in HOLD.items():
    paths = daily_paths(ev[side != 0], prices, mkt, hold)
    days = mkt.index[(mkt.index >= start) & (mkt.index <= paths["date"].max())]
    for col in ["ret", "ar"]:
        pre = "ar" if col == "ar" else "r"
        logret = ev[f"{pre}_day1"] + (ev[f"{pre}_drift"] if exit_ == "t5" else 0)
        for c in [float(x) for x in args.costs.split(",")]:
            eq = calendar_time(paths, side, days, cost_bp=c, col=col, weighting="equal")
            sm = calendar_time(paths, side, days, cost_bp=c, col=col, weighting="sum")
            rows.append({"exit": exit_, "returns": col, "cost_bp": c, **event_stats(ev, side, logret, c),
                         "days": len(eq), "eq_mean_bp": eq.mean() * 1e4, "eq_sharpe": sharpe(eq),
                         "sum_sharpe": sharpe(sm)})

pd.set_option("display.width", 200)
print(pd.DataFrame(rows).round(3).to_string(index=False))
