"""Add a permno column to the universe csv, looked up in CRSP by ticker on the firm's first event date.

Usage: python scripts/add_permno.py --universe universe_pilot.csv --events data/events_8k_202_pilot.csv
Check the printed permnos by hand once (company name in CRSP vs universe).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.prices import connect, find_permno  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--universe", default="universe_pilot.csv")
p.add_argument("--events", default="data/events_8k_202_pilot.csv")
p.add_argument("--wrds-user", default=None)
args = p.parse_args()

universe = pd.read_csv(args.universe)
events = pd.read_csv(args.events)
first_day = events.groupby("ticker")["filing_date"].min()
db = connect(args.wrds_user)
universe["permno"] = [find_permno(db, t, first_day[t]) for t in universe["ticker"]]
universe.to_csv(args.universe, index=False)
print(universe.to_string(index=False))
