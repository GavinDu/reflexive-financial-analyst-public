"""Risk analytics and walk-forward evaluation for the research sandbox.

Sandbox rule: no feature (factor, strategy variant, parameter set) may
influence the live portfolio until it clears the promotion protocol measured
here. This module is the honest-measurement half; reflexive/research.py is
the gating half.

Conventions
-----------
* Returns are daily simple returns (a pd.Series). Losses are negative numbers;
  VaR/ES are reported as negative numbers (the loss quantile).
* ``walk_forward`` is anchored with frozen weights: each fold builds the
  market state on the train window only, computes the strategy's weights, and
  holds the *last* train weight vector through the test window. This is exact
  for the slow strategies (monthly/quarterly/yearly cadence) and conservative
  for daily ones -- it understates responsiveness, never overstates it. The
  production daily loop recomputes weights every day, so treat walk-forward
  numbers as a lower bound on signal responsiveness.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import backtest


def _drawdown(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1


def risk_report(returns: pd.Series, freq: int = 252) -> dict:
    """Full risk/reward workup of a daily return series."""
    r = pd.Series(returns).dropna().astype(float)
    n = len(r)
    if n < 2:
        raise ValueError("need at least 2 return observations")
    ann = r.mean() * freq
    vol = r.std(ddof=1) * np.sqrt(freq)
    downside = r[r < 0]
    down_vol = downside.std(ddof=1) * np.sqrt(freq) if len(downside) > 1 else np.nan
    eq = (1 + r).cumprod()
    dd = _drawdown(eq)
    max_dd = float(dd.min())
    # longest drawdown duration in trading days
    trough = dd.idxmin()
    peak_eq = eq.loc[:trough].idxmax()
    locs = eq.index.get_indexer_for([peak_eq, trough])
    dd_days = int(abs(locs[1] - locs[0]))

    var95 = float(r.quantile(0.05))
    var99 = float(r.quantile(0.01))
    es95 = float(r[r <= r.quantile(0.05)].mean())
    es99 = float(r[r <= r.quantile(0.01)].mean())
    wins = r[r > 0]
    losses = r[r < 0]
    profit_factor = (
        float(wins.sum() / -losses.sum())
        if len(losses) and losses.sum() != 0
        else np.nan
    )
    ulcer = float(np.sqrt((dd**2).mean()) * 100)  # ulcer index, %

    return {
        "n_days": n,
        "total_return": float(eq.iloc[-1] - 1),
        "annualized": float(ann),
        "volatility": float(vol),
        "sharpe": float(ann / vol) if vol else np.nan,
        "sortino": float(ann / down_vol)
        if down_vol and not np.isnan(down_vol)
        else np.nan,
        "calmar": float(ann / -max_dd) if max_dd < 0 else np.nan,
        "var95_daily": var95,
        "var99_daily": var99,
        "es95_daily": es95,
        "es99_daily": es99,
        "max_drawdown": max_dd,
        "max_dd_duration_days": dd_days,
        "ulcer_index_pct": ulcer,
        "skew": float(r.skew()),
        "kurtosis": float(r.kurtosis()),
        "win_rate": float(len(wins) / n),
        "profit_factor": profit_factor,
    }


def regime_report(returns: pd.Series, regimes: pd.Series, freq: int = 252) -> dict:
    """Risk metrics conditioned on a regime label series.

    ``regimes`` is descriptive conditioning only (e.g. the accelerator's
    state labels); it never enters the trading decision. A feature that only
    works in one regime fails the promotion gate on its worst regime.
    """
    r = pd.Series(returns).dropna()
    regimes = pd.Series(regimes).reindex(r.index)
    out = {}
    for regime in sorted(regimes.dropna().unique()):
        rr = r[regimes == regime]
        if len(rr) < 10:
            continue
        full = risk_report(rr, freq=freq)
        out[str(regime)] = {
            "n_days": full["n_days"],
            "annualized": full["annualized"],
            "volatility": full["volatility"],
            "sharpe": full["sharpe"],
            "max_drawdown": full["max_drawdown"],
            "var95_daily": full["var95_daily"],
        }
    return out


def benchmark_report(strat: pd.Series, bench: pd.Series, freq: int = 252) -> dict:
    """Strategy vs a benchmark (e.g. SPY buy-and-hold)."""
    s = pd.Series(strat).dropna().astype(float)
    b = pd.Series(bench).dropna().astype(float)
    idx = s.index.intersection(b.index)
    s, b = s.loc[idx], b.loc[idx]
    if len(s) < 2:
        raise ValueError("need at least 2 overlapping observations")
    active = s - b
    cov = np.cov(s, b, ddof=1)
    beta = float(cov[0, 1] / cov[1, 1]) if cov[1, 1] else np.nan
    alpha = float((s.mean() - beta * b.mean()) * freq) if not np.isnan(beta) else np.nan
    te = float(active.std(ddof=1) * np.sqrt(freq))
    ir = float(active.mean() * freq / te) if te else np.nan
    rel_eq = (1 + s).cumprod() / (1 + b).cumprod()
    rel_dd = float((rel_eq / rel_eq.cummax() - 1).min())
    return {
        "alpha_annualized": alpha,
        "beta": beta,
        "tracking_error": te,
        "information_ratio": ir,
        "correlation": float(s.corr(b)),
        "max_relative_drawdown": rel_dd,
        "n_days": len(s),
    }


def walk_forward(
    close: pd.DataFrame,
    build_state,
    weight_fn,
    train_days: int = 756,
    test_days: int = 63,
    step_days: int | None = None,
    cost_bps: float = 5,
    volume: pd.DataFrame | None = None,
    macro: pd.DataFrame | None = None,
    freq: int = 252,
) -> dict:
    """Anchored walk-forward with frozen weights (see module docstring).

    build_state(close_slice, volume_slice, macro_slice) -> MarketState
    weight_fn(state) -> DataFrame of target weights (same contract as
    reflexive/strategies.py functions).
    """
    step_days = step_days or test_days
    idx = close.index
    folds, positions = [], []
    start = train_days
    while start + test_days <= len(idx):
        tr = slice(start - train_days, start)
        te = slice(start, start + test_days)
        state = build_state(
            close.iloc[tr],
            volume.iloc[tr] if volume is not None else None,
            macro=macro.iloc[tr] if macro is not None else None,
        )
        w = weight_fn(state)
        w = w[[c for c in w.columns if not c.startswith("_")]]
        last = w.iloc[-1]
        pos = pd.DataFrame([last.values] * test_days, index=idx[te], columns=w.columns)
        folds.append(
            {
                "train_start": str(idx[tr.start]),
                "train_end": str(idx[tr.stop - 1]),
                "test_start": str(idx[te.start]),
                "test_end": str(idx[te.stop - 1]),
            }
        )
        positions.append(pos)
        start += step_days
    if not folds:
        raise ValueError("no complete folds: need train_days + test_days <= len(close)")
    oos_pos = pd.concat(positions)
    # turnover at fold boundaries is real; within-fold it is zero by construction
    bt = backtest(close.reindex(oos_pos.index), oos_pos, cost_bps=cost_bps)
    return {
        "positions": oos_pos,
        "returns": bt["returns"],
        "stats": bt["stats"],
        "risk": risk_report(bt["returns"], freq=freq),
        "folds": folds,
        "n_folds": len(folds),
    }


def promotion_gates(
    oos_risk: dict, regimes: dict, bench: dict, thresholds: dict
) -> list[dict]:
    """Evaluate the promotion gate checklist. Every gate must pass."""
    worst_regime_sharpe = min(
        (v["sharpe"] for v in regimes.values() if not np.isnan(v["sharpe"])),
        default=np.nan,
    )
    checks = [
        ("oos_sharpe", oos_risk["sharpe"], thresholds["min_oos_sharpe"], ">="),
        (
            "oos_max_drawdown",
            oos_risk["max_drawdown"],
            thresholds["max_oos_drawdown"],
            ">=",
        ),
        ("oos_var95_daily", oos_risk["var95_daily"], thresholds["min_oos_var95"], ">="),
        (
            "worst_regime_sharpe",
            worst_regime_sharpe,
            thresholds["min_regime_sharpe"],
            ">=",
        ),
        (
            "information_ratio",
            bench["information_ratio"],
            thresholds["min_information_ratio"],
            ">=",
        ),
        ("oos_calmar", oos_risk["calmar"], thresholds["min_oos_calmar"], ">="),
    ]
    out = []
    for name, value, thresh, op in checks:
        passed = bool(value >= thresh) if not np.isnan(value) else False
        out.append(
            {
                "gate": name,
                "value": (None if np.isnan(value) else float(value)),
                "threshold": float(thresh),
                "op": op,
                "passed": passed,
            }
        )
    return out
