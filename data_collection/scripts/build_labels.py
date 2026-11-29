"""events csv -> labels csv (one row per event).

Usage: python scripts/build_labels.py --events data/events_8k_202_pilot.csv --out data/labels_8k_202_pilot.csv
Prices come from yfinance (auto_adjust=True), cached in data/raw/prices/.
The first tradeable day uses SPY trading days, so weekends and market holidays are skipped.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.edgar import first_trade_date  # noqa: E402
from src.prices import load_prices  # noqa: E402
from src.returns import event_labels  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--events", default="data/events_8k_202_pilot.csv")
p.add_argument("--out", default="data/labels_8k_202_pilot.csv")
p.add_argument("--start", default="2013-01-01")  # early enough for the beta window of 2015 events
p.add_argument("--end", default="2025-02-01")    # late enough for t+5 of late-2024 events
p.add_argument("--market", default="SPY")
args = p.parse_args()

events = pd.read_csv(args.events)
events["accepted_et"] = pd.to_datetime(events["accepted_et"], utc=True).dt.tz_convert("America/New_York")
mkt = load_prices(args.market, args.start, args.end)

rows = []
for ticker, group in events.groupby("ticker"):
    px = load_prices(ticker, args.start, args.end)
    print(f"{ticker}: {len(px)} price rows")
    for ev in group.itertuples():
        t1 = first_trade_date(ev.accepted_et, mkt.index)
        lab = event_labels(px, mkt, t1)
        rows.append({"ticker": ticker, "accession": ev.accession, "accepted_et": ev.accepted_et,
                     "session": ev.session, "t1": t1, **lab})

labels = pd.DataFrame(rows).sort_values("accepted_et")
labels.to_csv(args.out, index=False)
print(f"saved {len(labels)} rows to {args.out}; {labels['ar_total'].notna().sum()} have labels")
