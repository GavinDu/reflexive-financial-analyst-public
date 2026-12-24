"""Self-financing vectorized portfolio screening; no brokerage fill claim.

The lower-level return engine explicitly chooses an interval-start or
interval-end fill clock. The default interval-start mode requires weights that
were executable BEFORE the interval's first price. The public EOD backtester
uses interval-end fills at the next observed close, never harvesting the price
move before that close. Between trades, holdings drift with realized returns.
Cash may be residual or represented explicitly by a zero-return CASH
column. Both earn the configured risk-free annual yield once (subject to
short-sale collateral restrictions) and pay no trade fee. Expenses are
deducted at the modeled execution clock.

This is an idealized execution-at-observed-price screen. It does not certify
quotes, exchange availability, impact, settlement, borrow or tax lots.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _strict_numeric_parameter(
    value: object, name: str, *, minimum: float, maximum: float | None = None,
) -> float:
    """Align the canonical model with native engine parameter type contracts."""
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a strictly typed finite number")
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if (not np.isfinite(number) or number < minimum
            or (maximum is not None and number > maximum)):
        raise ValueError(f"{name} outside finite model bounds")
    return number


def _typed_numeric_frame(frame: object, name: str) -> None:
    """Reject lossy object/string and boolean Pandas numeric coercion."""
    if (not isinstance(frame, pd.DataFrame)
            or not frame.columns.is_unique
            or any(getattr(dtype, "kind", "") not in "iuf"
                   for dtype in frame.dtypes)):
        raise ValueError(f"{name} requires typed numeric DataFrame columns")


def backtest_from_returns(asset_returns: pd.DataFrame, positions: pd.DataFrame,
                          cost_bps: float = 5.0, risk_free: float = 0.0,
                          rebalance_flags: pd.Series | None = None,
                          borrow_bps: float = 0.0,
                          rebalance_at: str = "interval_start") -> dict:
    """Compute net returns by marking to market and paying every actual rebalance.

    If `rebalance_flags` is omitted, every row is a target rebalance. This is
    appropriate for a daily *rebalanced* target, and turnover is measured from
    the actual **drifted** allocation, not from the previous target vector.

    `interval_start` requires a genuinely actionable pre-interval target
    (e.g. independently observed prior session execution). `interval_end`
    marks the held portfolio first, then trades at this row's observed close.
    It never applies the new weight to the return already realized.
    """
    r, rv, pv, flags, traded, cost_bps, borrow_bps, risk_free = _prepare_backtest(
        asset_returns, positions, cost_bps, risk_free, rebalance_flags,
        borrow_bps, rebalance_at)
    interval_end = rebalance_at == "interval_end"
    observed_weights, returns, turnovers, fees, values = _simulate_python(
        rv, pv, flags, traded, cost_bps, borrow_bps, risk_free, interval_end)
    return _assemble_backtest(
        r, observed_weights, returns, turnovers, fees, values, risk_free,
        rebalance_at)


def _prepare_backtest(asset_returns, positions, cost_bps, risk_free,
                      rebalance_flags, borrow_bps, rebalance_at):
    if rebalance_at not in ("interval_start", "interval_end"):
        raise ValueError("unknown rebalance execution clock")
    cost_bps = _strict_numeric_parameter(
        cost_bps, "cost_bps", minimum=0.0, maximum=1000.0)
    borrow_bps = _strict_numeric_parameter(
        borrow_bps, "borrow_bps", minimum=0.0)
    risk_free = _strict_numeric_parameter(
        risk_free, "risk_free", minimum=-1.0, maximum=10.0)
    _typed_numeric_frame(asset_returns, "asset_returns")
    _typed_numeric_frame(positions, "positions")
    r = asset_returns.copy()
    p = positions.reindex(index=r.index, columns=r.columns)
    if (len(r) < 2 or r.columns.empty or not r.index.is_unique
            or not r.index.is_monotonic_increasing
            or not r.columns.is_unique):
        raise ValueError("returns require >=2 sorted unique dates and unique assets")
    if p.isna().any().any() or r.isna().any().any():
        raise ValueError("returns and targets must be fully aligned")
    _typed_numeric_frame(p, "aligned_positions")
    rv, pv = r.to_numpy(dtype=float), p.to_numpy(dtype=float)
    if (not np.isfinite(rv).all() or not np.isfinite(pv).all()
            or (rv < -1.0).any() or (np.abs(pv).sum(axis=1) > 1 + 1e-8).any()
            or (pv.sum(axis=1) > 1 + 1e-8).any()):
        raise ValueError("invalid asset returns or gross-leveraged target weights")
    if rebalance_flags is None:
        # Opting out of a discrete event mask explicitly means daily
        # rebalancing at the configured interval clock, not sparse signals.
        flags = np.ones(len(r), dtype=bool)
    else:
        if not isinstance(rebalance_flags, pd.Series):
            raise TypeError("rebalance flags must be a boolean Series")
        if (not pd.api.types.is_bool_dtype(rebalance_flags.dtype)
                or not rebalance_flags.index.is_unique
                or not rebalance_flags.index.equals(r.index)
                or rebalance_flags.isna().any()):
            # Numeric 1/0 compares equal to True/False in Python; never let
            # a numeric factor column masquerade as an executable event mask.
            raise ValueError(
                "rebalance flags must be complete aligned typed booleans")
        flags = rebalance_flags.to_numpy(dtype=bool)
    traded = np.array([symbol != "CASH" for symbol in r.columns])
    # CASH is cash, never a shortable asset or synthetic financing sleeve.
    # Negative explicit CASH alongside positive residual cash creates a
    # phantom signed position and incorrectly treats borrowing as funding.
    if (~traded).any() and (pv[:, ~traded] < -1e-10).any():
        raise ValueError("negative explicit CASH target is not permitted")
    # Explicit CASH is a cash-equivalent accounting sleeve, NOT a risky
    # return-bearing security. Credit the configured risk-free rate once
    # across explicit+residual cash; reject a second return stream.
    if (~traded).any() and np.abs(rv[:, ~traded]).max() > 1e-12:
        raise ValueError("CASH price returns must be zero; set risk_free for cash yield")
    return r, rv, pv, flags, traded, cost_bps, borrow_bps, risk_free


def _simulate_python(rv, pv, flags, traded, cost_bps, borrow_bps, risk_free,
                     interval_end):
    holdings = np.zeros(pv.shape[1], dtype=float)
    cash = 1.0
    values, returns, turnovers, fees = [], [], [], []
    observed_weights = []
    daily_cash_yield = (1 + risk_free) ** (1 / 252) - 1
    for t in range(len(rv)):
        nav_before = float(cash + holdings.sum())
        if not np.isfinite(nav_before) or nav_before <= 0:
            raise ValueError("portfolio NAV exhausted before trade")
        turnover = 0.0
        fee = 0.0

        if not interval_end and flags[t]:
            # Caller must prove the target was actionable before rv[t].
            desired = pv[t]
            preweights = holdings / nav_before
            turnover = float(np.abs((desired - preweights)[traded]).sum())
            fee = nav_before * turnover * cost_bps / 10000.0
            nav_after_cost = nav_before - fee
            if nav_after_cost <= 0:
                raise ValueError("trading cost exhausts portfolio NAV")
            holdings = desired * nav_after_cost
            cash = (1 - float(desired.sum())) * nav_after_cost

        # Accrue the return on PRE-EXISTING positions, not on a position
        # whose decision and close-fill only become known at the row's end.
        # An interval-end series starts with its first close as initial NAV;
        # there is no preceding observed period on which to earn cash yield.
        explicit_cash = float(holdings[~traded].sum())
        interest_base = max(0.0, min(cash + explicit_cash, nav_before - fee))
        borrow_fee = float(np.maximum(-holdings[traded], 0).sum()
                           * borrow_bps / (252 * 10000.0))
        if not interval_end or t > 0:
            cash += interest_base * daily_cash_yield - borrow_fee
        holdings *= (1 + rv[t])
        nav_after_market = float(cash + holdings.sum())
        if not np.isfinite(nav_after_market) or nav_after_market <= 0:
            raise ValueError("asset return or cash yield exhausts portfolio NAV")

        if interval_end and flags[t]:
            # Execution occurs at the close *after* rv[t] was realized.
            # Its transaction fee belongs to this closing NAV, while the
            # new exposure first earns rv[t+1].
            desired = pv[t]
            preweights = holdings / nav_after_market
            turnover = float(np.abs((desired - preweights)[traded]).sum())
            fee = nav_after_market * turnover * cost_bps / 10000.0
            nav_after_cost = nav_after_market - fee
            if nav_after_cost <= 0:
                raise ValueError("trading cost exhausts portfolio NAV")
            holdings = desired * nav_after_cost
            cash = (1 - float(desired.sum())) * nav_after_cost
        nav_end = float(cash + holdings.sum())
        if not np.isfinite(nav_end) or nav_end <= 0:
            raise ValueError("portfolio NAV exhausted after rebalance")
        observed_weights.append((holdings / nav_end).copy())
        returns.append(nav_end / nav_before - 1.0)
        turnovers.append(turnover)
        fees.append(fee / nav_before)
        values.append(nav_end)
    return observed_weights, returns, turnovers, fees, values


def _assemble_backtest(r, observed_weights, returns, turnovers, fees, values,
                       risk_free, rebalance_at):
    daily_cash_yield = (1 + risk_free) ** (1 / 252) - 1
    ret_series = pd.Series(returns, index=r.index, name="strategy_net_return")
    equity_series = pd.Series(values, index=r.index, name="equity")
    turnover_series = pd.Series(turnovers, index=r.index, name="turnover")
    fee_series = pd.Series(fees, index=r.index, name="fees_fraction_of_nav")
    vol = float(ret_series.std(ddof=1) * np.sqrt(252))
    ann = float((ret_series.mean() - daily_cash_yield) * 252)
    # Include the initial unit NAV in the high-water mark: otherwise a
    # first-session loss looks like zero drawdown.
    dd = equity_series / np.maximum(equity_series.cummax(), 1.0) - 1.0
    return {
        "equity": equity_series, "returns": ret_series,
        "turnover": turnover_series, "fees": fee_series,
        "held_weights": pd.DataFrame(observed_weights, columns=r.columns, index=r.index),
        "drawdown": dd,
        "stats": {
            "total_return": float(equity_series.iloc[-1] - 1),
            "annualized": float(ret_series.mean() * 252),
            "volatility": vol,
            "sharpe": float(ann / vol) if vol > 0 else float("nan"),
            "max_drawdown": float(dd.min()),
            "avg_turnover": float(turnover_series.mean()),
            "total_turnover": float(turnover_series.sum()),
            "total_fee_fraction": float(fee_series.sum()),
            "n_days": len(r),
        },
        "execution_assumptions": (
            f"idealized observed-price {rebalance_at} fill; "
            "shorts collateralized; borrow bps assumed; venue/calendar, "
            "overnight fill availability, margin and liquidation omitted"
        ),
    }


def backtest(close: pd.DataFrame, weights: pd.DataFrame,
             cost_bps: float = 5, risk_free: float = 0.0) -> dict:
    """Treat EOD signals as known only *after* their source close.

    A signal calculated from close t is assumed filled at the observed CLOSE
    of t+1 (not the start of interval t -> t+1). The intervening price move
    cannot accrue to that signal; it earns returns starting t+1 -> t+2.
    This conservative next-close research model is not a venue fill claim.
    Target weights are not rebalanced between recorded signal dates.
    """
    _typed_numeric_frame(close, "close")
    if not isinstance(weights, pd.DataFrame):
        raise TypeError("weights requires a DataFrame")
    if (close.empty or len(close) < 2 or not close.index.is_unique
            or not close.index.is_monotonic_increasing
            or not close.columns.is_unique):
        raise ValueError("close must have sorted unique dates and columns")
    # The public adapter is a one-close-per-observed-SESSION EOD model,
    # unlike backtest_from_returns, which accepts arbitrary return intervals.
    # Two distinct intraday stamps within one UTC day must not be interpreted
    # as two executable daily closes or a legitimate next-source fill.
    if (not isinstance(close.index, pd.DatetimeIndex)
            or close.index.hasnans):
        raise ValueError("canonical EOD requires observed datetime source sessions")
    source_days = (close.index.tz_convert("UTC").normalize()
                   if close.index.tz is not None else close.index.normalize())
    if not source_days.is_unique:
        raise ValueError("canonical EOD requires one observed bar per UTC session")
    if (not isinstance(weights.index, pd.DatetimeIndex)
            or weights.index.hasnans):
        raise ValueError("canonical EOD requires observed datetime signal sessions")
    cv = close.to_numpy(dtype=float)
    if not np.isfinite(cv).all() or (cv <= 0).any():
        raise ValueError("close prices must be finite and positive")
    if (weights.empty or not weights.index.is_unique
            or not weights.index.is_monotonic_increasing):
        raise ValueError("weight index must be nonempty, unique and sorted")
    if not weights.index.isin(close.index).all():
        raise ValueError("signals must align exactly with observed price sessions")
    if any(type(column) is not str for column in weights.columns):
        raise ValueError("weights requires named asset columns")
    w = weights[[c for c in weights.columns if not c.startswith("_")]]
    # Preserve deliberately ignored metadata/diagnostic underscore fields,
    # but never coerce an actual numeric target column from strings/bools.
    _typed_numeric_frame(w, "asset_weights")
    if set(w.columns) - set(close.columns):
        raise ValueError("signal targets contain unknown assets")
    aligned = w.reindex(close.index).ffill().fillna(0.0)
    aligned = aligned.reindex(columns=close.columns, fill_value=0.0)
    scheduled = pd.Series(close.index.isin(weights.index), index=close.index)
    held_target = aligned.shift(1).fillna(0.0)
    execute = scheduled.shift(1, fill_value=False).astype(bool)
    rets = close.pct_change(fill_method=None).fillna(0.0)
    return backtest_from_returns(rets, held_target, cost_bps=cost_bps,
                                 risk_free=risk_free, rebalance_flags=execute,
                                 rebalance_at="interval_end")


def print_stats(name, res):
    print(f"\n== {name} ==")
    for k in ("total_return", "annualized", "volatility", "sharpe",
              "max_drawdown", "avg_turnover"):
        value = res["stats"][k]
        print(f"  {k:14s}: {value:+.3f}" if isinstance(value, float)
              else f"  {k}: {value}")
