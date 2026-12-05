"""Paths and cached CRSP prices shared with data_collection/."""
import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DC = ROOT / "data_collection"
MODELING = ROOT / "modeling"
CRSP_CACHE = DC / "data" / "raw" / "crsp"
SPY_PERMNO = 84398  # SPY in CRSP (the cache file build_labels.py wrote for --market SPY)

# data_collection/src/prices.py, loaded by path because both folders have a package named src
_spec = importlib.util.spec_from_file_location("dc_prices", DC / "src" / "prices.py")
dc_prices = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dc_prices)


def cached_prices(permno):
    """Adjusted open/close by date from the CRSP cache (no WRDS connection needed)."""
    return dc_prices.crsp_to_prices(pd.read_csv(CRSP_CACHE / f"{int(permno)}.csv"))
