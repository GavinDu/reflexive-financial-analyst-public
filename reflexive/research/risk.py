"""Risk analytics and walk-forward evaluation for the research sandbox.

Sandbox rule: no feature (factor, strategy variant, parameter set) may
influence the live portfolio until it clears the promotion protocol measured
here. This module is the honest-measurement half; reflexive/research.py is
the gating half.

Conventions
-----------
* Returns are daily simple returns (a pd.Series). Losses are negative numbers;
  VaR/ES are reported as negative numbers (the loss quantile).
* ``walk_forward`` is anchored with frozen weights: each fold builds
  signals using the training window only; the first hypothetical entry
  occurs at the next TEST close, not before the first test return. Frozen
  exposures thereafter miss within-fold rebalance opportunities and can
  either improve or degrade returns. Neither the model's closing auction
  fills nor any performance lower bound is externally verified.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import backtest_from_returns


def scenario_cvar_loss(scenario_returns: np.ndarray,
                       weights: np.ndarray,
                       alpha: float = 0.95) -> float:
    """Positive CVaR of portfolio losses under a joint scenario matrix.

    Canonical deterministic risk check used by the RFA decision gate.
    For each scenario: loss = -(asset_returns @ final_portfolio_weights).
    Unlike a normal-model VaR, this retains whatever tail dependence and
    shocks actually occur in the supplied scenarios. It does NOT certify
    that the scenario generator is representative or point-in-time safe.
    """
    r = np.asarray(scenario_returns, dtype=float)
    w = np.asarray(weights, dtype=float)
    if (r.ndim != 2 or w.ndim != 1 or r.shape[0] == 0
            or r.shape[1] != len(w) or not np.isfinite(r).all()
            or not np.isfinite(w).all() or not 0 < alpha < 1):
        raise ValueError("invalid CVaR scenario matrix, weights, or alpha")
    # Finite input arrays are NOT proof of finite portfolio products,
    # quantile interpolation or tail sums. Nonfinite CVaR otherwise
    # defeats cvar > budget checks (NaN comparisons are always False).
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            losses = -(r @ w)
            if not np.isfinite(losses).all():
                raise ValueError("nonfinite scenario portfolio losses")
            threshold = float(np.quantile(losses, alpha))
            result = threshold + float(
                np.maximum(losses - threshold, 0.0).mean() / (1 - alpha))
    except FloatingPointError as exc:
        raise ValueError("scenario CVaR numeric overflow") from exc
    if not np.isfinite(result):
        raise ValueError("scenario CVaR must remain finite")
    return result


def _drawdown(equity: pd.Series) -> pd.Series:
    """Drawdown on unit-initial-NAV equity, INCLUDING the initial $1 peak.

    Without the initial peak, a first-session crash is misreported as 0%
    drawdown and can incorrectly clear a strategy promotion threshold.
    """
    return equity / np.maximum(equity.cummax(), 1.0) - 1


def risk_report(returns: pd.Series, freq: int = 252) -> dict:
    """Full risk/reward workup of a daily return series."""
    r = pd.Series(returns).astype(float)
    n = len(r)
    if n < 2:
        raise ValueError("need at least 2 return observations")
    # Dropping a missing or nonfinite adverse return fabricates a different
    # historical strategy and can create a false max-drawdown pass.
    if (not np.isfinite(r.to_numpy()).all() or (r < -1).any()
            or not isinstance(freq, int) or isinstance(freq, bool)
            or freq <= 0):
        raise ValueError("risk report requires complete finite realizable returns")
    ann = r.mean() * freq
    vol = r.std(ddof=1) * np.sqrt(freq)
    downside = r[r < 0]
    down_vol = downside.std(ddof=1) * np.sqrt(freq) if len(downside) > 1 else np.nan
    eq = (1 + r).cumprod()
    dd = _drawdown(eq)
    max_dd = float(dd.min())
    # Peak-to-trough duration measured in observed sessions. Peak can be
    # the virtual initial NAV=1 at position -1, BEFORE the first return.
    trough_pos = int(np.argmin(dd.to_numpy()))
    prefix = eq.iloc[:trough_pos + 1].to_numpy()
    peak_pos = int(np.argmax(prefix)) if prefix.max() >= 1 else -1
    dd_days = trough_pos - peak_pos

    var95 = float(r.quantile(0.05))
    var99 = float(r.quantile(0.01))
    es95 = float(r[r <= r.quantile(0.05)].mean())
    es99 = float(r[r <= r.quantile(0.01)].mean())
    wins = r[r > 0]
    losses = r[r < 0]
    profit_factor = (float(wins.sum() / -losses.sum())
                     if len(losses) and losses.sum() != 0 else np.nan)
    ulcer = float(np.sqrt((dd ** 2).mean()) * 100)  # ulcer index, %

    return {
        "n_days": n,
        "total_return": float(eq.iloc[-1] - 1),
        "annualized": float(ann),
        "volatility": float(vol),
        "sharpe": float(ann / vol) if vol else np.nan,
        "sortino": float(ann / down_vol) if down_vol and not np.isnan(down_vol) else np.nan,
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


def walk_forward(close: pd.DataFrame, build_state, weight_fn,
                 train_days: int = 756, test_days: int = 63,
                 step_days: int | None = None, cost_bps: float = 5,
                 volume: pd.DataFrame | None = None,
                 macro: pd.DataFrame | None = None,
                 freq: int = 252) -> dict:
    """Anchored walk-forward with frozen weights (see module docstring).

    build_state(close_slice, volume_slice, macro_slice) -> MarketState
    weight_fn(state) -> DataFrame of target weights (same contract as
    reflexive/strategies.py functions).
    """
    step_days = step_days or test_days
    if step_days != test_days:
        raise ValueError("walk-forward requires nonoverlapping contiguous test folds")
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
        # Undefined training signals mean zero exposure (cash), not NaN P&L.
        last = w.iloc[-1].fillna(0.0)
        pos = pd.DataFrame([last.values] * test_days,
                           index=idx[te], columns=w.columns)
        folds.append({"train_start": str(idx[tr.start]),
                      "train_end": str(idx[tr.stop - 1]),
                      "test_start": str(idx[te.start]),
                      "test_end": str(idx[te.stop - 1])})
        positions.append(pos)
        start += step_days
    if not folds:
        raise ValueError("no complete folds: need train_days + test_days <= len(close)")
    oos_pos = pd.concat(positions)
    # Train-end weights become actionable no earlier than the next
    # observed TEST close. Do not grant first-test-day close-to-close
    # returns to a decision formed using the preceding train-end close.
    # Hold the previous fold's exposure until the new close rebalance;
    # the first fold starts in cash. This is conservative next-close
    # execution screening, not an observed venue fill.
    asset_rets = close.pct_change(fill_method=None).loc[oos_pos.index]
    asset_rets = asset_rets.reindex(columns=oos_pos.columns)
    # Only trade at a fold's first test close. Between those closings,
    # actual holdings drift rather than assuming free daily rebalancing.
    first_test_days = {pd.Timestamp(f["test_start"]) for f in folds}
    rebalance = pd.Series(
        [t in first_test_days for t in oos_pos.index], index=oos_pos.index)
    bt = backtest_from_returns(asset_rets, oos_pos, cost_bps=cost_bps,
                               rebalance_flags=rebalance,
                               rebalance_at="interval_end")
    return {
        "positions": oos_pos,
        "returns": bt["returns"],
        "stats": bt["stats"],
        "risk": risk_report(bt["returns"], freq=freq),
        "folds": folds,
        "n_folds": len(folds),
        "execution_clock": "first_test_close_after_train_end",
        "execution_assumptions": bt["execution_assumptions"],
    }


def promotion_gates(oos_risk: dict, regimes: dict, bench: dict,
                    thresholds: dict) -> list[dict]:
    """Evaluate the promotion gate checklist. Every gate must pass."""
    worst_regime_sharpe = min((v["sharpe"] for v in regimes.values()
                               if not np.isnan(v["sharpe"])), default=np.nan)
    checks = [
        ("oos_sharpe", oos_risk["sharpe"], thresholds["min_oos_sharpe"], ">="),
        ("oos_max_drawdown", oos_risk["max_drawdown"], thresholds["max_oos_drawdown"], ">="),
        ("oos_var95_daily", oos_risk["var95_daily"], thresholds["min_oos_var95"], ">="),
        ("worst_regime_sharpe", worst_regime_sharpe, thresholds["min_regime_sharpe"], ">="),
        ("information_ratio", bench["information_ratio"], thresholds["min_information_ratio"], ">="),
        ("oos_calmar", oos_risk["calmar"], thresholds["min_oos_calmar"], ">="),
    ]
    out = []
    for name, value, thresh, op in checks:
        passed = bool(value >= thresh) if not np.isnan(value) else False
        out.append({"gate": name, "value": (None if np.isnan(value) else float(value)),
                    "threshold": float(thresh), "op": op, "passed": passed})
    return out
