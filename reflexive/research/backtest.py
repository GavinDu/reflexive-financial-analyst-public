"""Vectorized backtester."""
from __future__ import annotations

import numpy as np
import pandas as pd

def backtest(close, weights, cost_bps=5, risk_free=0.0):
    """Vectorized backtest.

    weights: DataFrame of target weights (rebalanced at each timestamp).
    Trades are executed at next close (weights.shift(1)); costs on turnover.
    """
    w = weights.reindex(close.index).fillna(0)
    # drop helper columns (e.g. _state, _risk_budget)
    w = w[[c for c in w.columns if not c.startswith("_")]]
    w = w.reindex(columns=[c for c in close.columns if c in w.columns]).fillna(0)

    rets = close.pct_change().fillna(0)
    pos = w.shift(1).fillna(0)
    turnover = pos.diff().abs().sum(axis=1)
    costs = turnover * cost_bps / 1e4
    strat = (pos * rets).sum(axis=1) - costs - risk_free / 252

    eq = (1 + strat).cumprod()
    ann = strat.mean() * 252
    vol = strat.std() * np.sqrt(252)
    sharpe = ann / vol if vol else np.nan
    dd = eq / eq.cummax() - 1
    stats = {
        "total_return": eq.iloc[-1] - 1,
        "annualized": ann,
        "volatility": vol,
        "sharpe": sharpe,
        "max_drawdown": dd.min(),
        "avg_turnover": turnover.mean(),
        "n_days": len(strat),
    }
    return {"equity": eq, "returns": strat, "stats": stats,
            "drawdown": dd, "turnover": turnover}


def print_stats(name, res):
    s = res["stats"]
    print(f"\n== {name} ==")
    for k in ("total_return", "annualized", "volatility", "sharpe",
              "max_drawdown", "avg_turnover"):
        v = s[k]
        print(f"  {k:14s}: {v:+.3f}" if isinstance(v, float) else f"  {k}: {v}")

