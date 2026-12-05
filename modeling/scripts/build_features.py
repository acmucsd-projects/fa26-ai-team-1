"""labels csv -> features csv (labels plus the price-only features in src/features.py).

Usage: python scripts/build_features.py --wrds-user YOUR_WRDS_USER
Prices come from the CRSP cache written by data_collection/scripts/build_labels.py.
Market cap (CRSP dsf_v2 dlycap, in $ thousands) is downloaded once and cached in data/raw/mcap.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import DC, MODELING, SPY_PERMNO, cached_prices  # noqa: E402
from src.features import FEATURES, prev_event_features, price_features  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--labels", default=str(DC / "data" / "labels_8k_202.csv"))
p.add_argument("--universe", default=str(DC / "universe_sp500_it.csv"))
p.add_argument("--mcap-cache", default=str(MODELING / "data" / "raw" / "mcap.csv"))
p.add_argument("--out", default=str(MODELING / "data" / "features_8k_202.csv"))
p.add_argument("--wrds-user", default=None)
args = p.parse_args()

lab = pd.read_csv(args.labels)
lab["t1"] = pd.to_datetime(lab["t1"])
permno = pd.read_csv(args.universe).drop_duplicates("ticker").set_index("ticker")["permno"]
lab["permno"] = lab["ticker"].map(permno)

mcap_path = Path(args.mcap_cache)
if not mcap_path.exists():
    import wrds
    db = wrds.Connection(wrds_username=args.wrds_user)
    q = ("SELECT permno, dlycaldt, dlycap FROM crsp_a_stock.dsf_v2 "
         "WHERE permno IN %(p)s AND dlycaldt BETWEEN '2013-01-01' AND '2025-02-01'")
    mc = db.raw_sql(q, params={"p": tuple(int(x) for x in lab["permno"].unique())})
    mcap_path.parent.mkdir(parents=True, exist_ok=True)
    mc.to_csv(mcap_path, index=False)
mc = pd.read_csv(mcap_path, parse_dates=["dlycaldt"]).set_index(["permno", "dlycaldt"])["dlycap"]

rows = []
for pn, g in lab.groupby("permno"):
    close = cached_prices(pn)["close"]
    for i, ev in g.iterrows():
        f = price_features(close, ev["t1"])
        cap = np.nan
        if ev["t1"] in close.index:
            day_t = close.index[close.index.get_loc(ev["t1"]) - 1]
            cap = mc.get((pn, day_t), np.nan)
        f["log_mcap"] = np.log(cap) if cap > 0 else np.nan
        rows.append(pd.Series(f, name=i))

out = lab.join(pd.DataFrame(rows)).join(prev_event_features(lab, cached_prices(SPY_PERMNO).index))
out["pre_market"] = (out["session"] == "pre_market").astype(int)
out = out.sort_values("t1")
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
out.to_csv(args.out, index=False)
print(f"saved {len(out)} rows to {args.out}")
print(out[FEATURES + ["vol_60", "beta", "pre_market"]].describe().T[["count", "mean", "std", "min", "max"]].round(3))
