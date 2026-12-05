"""Build the point-in-time S&P 500 IT universe from WRDS.

Usage: python scripts/build_universe.py --start 2015-01-01 --end 2024-12-31
Writes:
  data/universe_sp500_it_spells.csv  one row per spell (permno, gvkey, cik, start_date, end_date)
  universe_sp500_it.csv              one row per firm (ticker, cik, permno), input for collect_events.py
Then: collect_events.py --universe universe_sp500_it.csv --spells data/universe_sp500_it_spells.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.prices import connect  # noqa: E402
from src.universe import apply_gics_overrides, it_spells, last_ticker  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--start", default="2015-01-01")
p.add_argument("--end", default="2024-12-31")
p.add_argument("--wrds-user", default=None)
args = p.parse_args()

db = connect(args.wrds_user)
spells = it_spells(db, args.start, args.end)
spells["ticker"] = spells["permno"].map(last_ticker(db, spells["permno"].unique()))
spells = apply_gics_overrides(spells)  # Compustat GICS dates lag for GOOGL/META/V/MA
Path("data").mkdir(exist_ok=True)
spells.to_csv("data/universe_sp500_it_spells.csv", index=False)

firms = spells.drop_duplicates(["permno", "cik"])[["ticker", "cik", "permno", "company"]]
firms.to_csv("universe_sp500_it.csv", index=False)
print(f"{len(spells)} spells, {len(firms)} firms (permno-cik pairs)")
print("check: missing cik ->", spells["cik"].isna().sum(), "| permnos with >1 cik ->",
      (firms.groupby("permno")["cik"].nunique() > 1).sum())
