import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.backtest import assign_sides, calendar_time, sharpe_diff_test  # noqa: E402


def test_sides_use_previous_quarter_breakpoints():
    ev = pd.DataFrame({"t1": pd.to_datetime(["2022-01-10", "2022-01-11", "2022-01-12",
                                             "2022-04-10", "2022-04-11"]),
                       "s": [1.0, 2.0, 3.0, 100.0, -100.0]})
    side = assign_sides(ev, "s")
    assert list(side) == [0, 0, 0, 1, -1]  # Q1 has no previous quarter; Q2 uses Q1's terciles


def test_calendar_time_costs_and_weighting():
    days = pd.to_datetime(["2022-01-03", "2022-01-04"])
    paths = pd.DataFrame({"event": [0, 1, 2], "date": [days[0]] * 3, "ar": [0.01, 0.03, -0.02],
                          "cost_days": [2, 2, 2]})
    side = pd.Series({0: 1, 1: 1, 2: -1})
    eq = calendar_time(paths, side, days, cost_bp=10, weighting="equal")
    # long leg mean(0.01, 0.03) - 0.002 = 0.018; short leg -0.02 + 0.002 = -0.018
    assert np.isclose(eq.iloc[0], 0.036) and eq.iloc[1] == 0
    sm = calendar_time(paths, side, days, weighting="sum")
    assert np.isclose(sm.iloc[0], 0.06)


def test_sharpe_diff_matches_sharpe_difference():
    rng = np.random.default_rng(0)
    r1, r2 = rng.normal(0.001, 0.01, 500), rng.normal(0.0, 0.01, 500)
    diff, pval = sharpe_diff_test(r1, r2)
    sr = [r.mean() / r.std(ddof=0) * np.sqrt(252) for r in (r1, r2)]
    assert np.isclose(diff, sr[0] - sr[1]) and 0 < pval <= 1
