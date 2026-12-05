"""Tercile long-short backtest for any event signal.

1. Sides: events are grouped by calendar quarter of t1. Each event is compared with the 1/3 and 2/3
   quantiles of the signal in the PREVIOUS quarter (Bernard & Thomas 1989 use prior-quarter SUE
   breakpoints), so the side is known when the event arrives. Top third = long, bottom third = short.
   A quarter with no signal in the quarter before it is not traded.
2. Trades: enter at the open of t1 (first tradeable open). Exit at the close of t1 ("day1") or at
   the close of t+5 ("t5", 5 trading days held). Overnight (C_t -> O_{t+1}) cannot be traded and is
   only reported at event level as a reference.
3. Calendar-time portfolio (Fama 1998; Mitchell & Stafford 2000): each trading day the long leg holds
   all long positions open that day, same for the short leg; daily long-short return =
   long leg - short leg (a leg with no position that day counts as 0; a day with none is 0).
   Two weightings, see calendar_time: "equal" (equal weight inside each leg) and "sum" (fixed size
   per position).
4. Costs: `cost_bp` per side (one-way), charged on the entry day and on the exit day of each position.

ASSUMPTIONS (design choices): weights rebalanced daily inside a leg; simple returns;
abnormal daily return = r_stock - beta * r_SPY (beta-hedged); Sharpe uses every trading day in
the evaluated quarters, including days with no position.
"""
import numpy as np
import pandas as pd

HOLD = {"day1": 1, "t5": 5}  # trading days held, t1 included


def assign_sides(events, signal):
    """+1 long / -1 short / 0 middle or not traded, from previous-quarter tercile breakpoints."""
    q = events["t1"].dt.to_period("Q")
    side = pd.Series(0, index=events.index)
    for quarter in q.unique():
        prev = events.loc[q == quarter - 1, signal].dropna()
        if prev.empty:
            continue
        lo, hi = prev.quantile([1 / 3, 2 / 3])
        now = (q == quarter) & events[signal].notna()
        side[now & (events[signal] >= hi)] = 1
        side[now & (events[signal] <= lo)] = -1
    return side


def daily_paths(events, prices, mkt, hold):
    """Long-format daily simple returns of each event position: columns event, date, ret, ar.
    prices: dict permno -> DataFrame(open, close); mkt: SPY DataFrame(open, close)."""
    m_oc = mkt["close"] / mkt["open"] - 1  # SPY open -> close
    m_cc = mkt["close"].pct_change()      # SPY close -> close
    rows = []
    for i, ev in events.iterrows():
        px = prices[ev["permno"]]
        if ev["t1"] not in px.index:
            continue
        k = px.index.get_loc(ev["t1"])
        if k + hold > len(px):
            continue
        for j in range(k, k + hold):
            day = px.index[j]
            if j == k:  # entry day: open -> close
                r, m = px["close"].iloc[j] / px["open"].iloc[j] - 1, m_oc.get(day, np.nan)
            else:       # later days: close -> close
                r, m = px["close"].iloc[j] / px["close"].iloc[j - 1] - 1, m_cc.get(day, np.nan)
            cost_days = int(j == k) + int(j == k + hold - 1)  # entry and exit (both on day t1 if hold=1)
            rows.append({"event": i, "date": day, "ret": r, "ar": r - ev["beta"] * m,
                         "cost_days": cost_days})
    return pd.DataFrame(rows)


def calendar_time(paths, side, trading_days, cost_bp=0.0, col="ar", weighting="equal"):
    """Daily long-short returns on trading_days. paths from daily_paths; side from assign_sides.
    weighting="equal": each leg is an equal-weight portfolio of its open positions (classic
      calendar-time; a day with one open position puts the whole leg in that stock).
    weighting="sum": every position has the same fixed size, so daily P&L = sum of signed position
      returns (scale is arbitrary; Sharpe does not depend on it; the mean is per unit position)."""
    p = paths.assign(side=paths["event"].map(side))
    p = p[p["side"] != 0]
    p["net"] = p[col] - p["side"] * p["cost_days"] * cost_bp / 1e4  # cost lowers a long, raises a short
    agg = "mean" if weighting == "equal" else "sum"
    legs = p.groupby(["date", "side"])["net"].agg(agg).unstack().reindex(columns=[-1, 1]).fillna(0.0)
    ls = legs[1] - legs[-1]
    return ls.reindex(trading_days, fill_value=0.0)


def event_stats(events, side, ret, cost_bp=0.0):
    """Hit rate and mean of side * ret per traded event, net of 2 * cost_bp (entry + exit)."""
    s = side[side != 0]
    pnl = s * ret.loc[s.index] - 2 * cost_bp / 1e4
    pnl = pnl.dropna()
    return {"n_trades": len(pnl), "hit_rate": (pnl > 0).mean(), "mean_bp": pnl.mean() * 1e4,
            "t_stat": pnl.mean() / pnl.std(ddof=1) * np.sqrt(len(pnl))}


def sharpe(daily, periods=252):
    """Annualized Sharpe ratio of daily returns (no risk-free rate: the long-short is self-financing)."""
    return daily.mean() / daily.std(ddof=1) * np.sqrt(periods)


def sharpe_diff_test(r1, r2, lags=None):
    """Hook for comparing two strategies (e.g. verified vs unverified signal) on the same days.
    Ledoit & Wolf (2008) HAC delta-method test of SR1 - SR2 (per-period Sharpe ratios).
    SIMPLIFICATION: Newey-West (Bartlett) kernel with a fixed lag instead of the prewhitened
    Parzen kernel in the paper; LW also propose a studentized block bootstrap, not done here.
    Returns (difference of annualized Sharpe, two-sided p-value)."""
    from scipy.stats import norm
    r1, r2 = np.asarray(r1, float), np.asarray(r2, float)
    T = len(r1)
    m1, m2, g1, g2 = r1.mean(), r2.mean(), (r1 ** 2).mean(), (r2 ** 2).mean()
    v1, v2 = g1 - m1 ** 2, g2 - m2 ** 2
    diff = m1 / np.sqrt(v1) - m2 / np.sqrt(v2)
    grad = np.array([g1 / v1 ** 1.5, -g2 / v2 ** 1.5, -m1 / (2 * v1 ** 1.5), m2 / (2 * v2 ** 1.5)])
    y = np.column_stack([r1 - m1, r2 - m2, r1 ** 2 - g1, r2 ** 2 - g2])
    lags = int(4 * (T / 100) ** (2 / 9)) if lags is None else lags
    psi = y.T @ y / T
    for L in range(1, lags + 1):
        gamma = y[L:].T @ y[:-L] / T
        psi += (1 - L / (lags + 1)) * (gamma + gamma.T)
    se = np.sqrt(grad @ psi @ grad / T)
    return diff * np.sqrt(252), 2 * norm.sf(abs(diff / se))
