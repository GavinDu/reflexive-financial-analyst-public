"""Adapters from frames and records to the Rust core (``rfa_core``).

The callers still run their own Python versions of these rules. Each one moves over to
the core in a later change, and this module goes when the last one has.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from rfa_core import native as _native


def _as_1d(series: pd.Series) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(series, dtype=float), dtype=np.float64)


def max_drawdown(returns: list[float] | np.ndarray | pd.Series) -> float:
    """Maximum drawdown of a compounded return series."""
    r = np.asarray(returns, dtype=float)
    if not np.isfinite(r).all():
        raise ValueError("returns must contain only finite values")
    if len(r) == 0:
        return 0.0
    eq = np.cumprod(1.0 + r)
    return float(_native.max_drawdown(_as_1d(pd.Series(eq))))


def block_bootstrap_pvalue(
    diffs: Sequence[float], block: int = 21, n_boot: int = 2000, seed: int = 0
) -> dict:
    """One-sided p-value for mean(diffs) > 0 by a centred moving-block bootstrap."""
    from reflexive.research import selection_bias

    d = selection_bias._finite_array(diffs, "diffs")
    n = len(d)
    if type(block) is not int or block < 1 or type(n_boot) is not int or n_boot < 99:
        raise ValueError("invalid bootstrap controls")
    if n < 2 * block:
        return {
            "mean": float(d.mean()) if n else math.nan,
            "p_value": 1.0,
            "n": n,
            "block": block,
            "note": "too few observations",
        }
    if n * n_boot > 50_000_000:
        raise ValueError("bootstrap exceeds bounded work budget")
    rng = np.random.default_rng(seed)
    centred = d - d.mean()
    nb = math.ceil(n / block)
    starts = np.empty((n_boot, nb), dtype=np.int64)
    for i in range(n_boot):
        starts[i] = rng.integers(0, n - block + 1, nb)
    means = _native.block_bootstrap_means(
        np.ascontiguousarray(centred, dtype=np.float64), starts, block
    )
    observed = float(d.mean())
    p = (1 + int((np.asarray(means) >= observed).sum())) / (n_boot + 1)
    return {"mean": observed, "p_value": float(p), "n": n, "block": block}


def paired_block_bootstrap_pvalue(
    x: Sequence[float],
    y: Sequence[float],
    statistic,
    kernel: str,
    margin_daily: float = 0.0,
    block: int = 21,
    n_boot: int = 2000,
    seed: int = 0,
    tol: float = 1e-12,
) -> dict:
    """One-sided p-value for statistic(x, y) > 0 by a paired moving-block bootstrap."""
    from reflexive.research import selection_bias

    a = selection_bias._finite_array(x, "x")
    b = selection_bias._finite_array(y, "y")
    n = len(a)
    if len(b) != n:
        raise ValueError("paired series must be aligned")
    if type(block) is not int or block < 1 or type(n_boot) is not int or n_boot < 99:
        raise ValueError("invalid bootstrap controls")
    observed = float(statistic(a, b)) if n else math.nan
    if n < 2 * block or not math.isfinite(observed):
        return {
            "statistic": observed if math.isfinite(observed) else None,
            "p_value": 1.0,
            "n": n,
            "block": block,
            "note": "too few observations" if n < 2 * block else "statistic not finite",
        }
    if n * n_boot > 50_000_000:
        raise ValueError("bootstrap exceeds bounded work budget")
    rng = np.random.default_rng(seed)
    nb = math.ceil(n / block)
    starts = np.empty((n_boot, nb), dtype=np.int64)
    for i in range(n_boot):
        starts[i] = rng.integers(0, n - block + 1, nb)
    exceed = _native.paired_bootstrap_exceed(
        np.ascontiguousarray(a, dtype=np.float64),
        np.ascontiguousarray(b, dtype=np.float64),
        starts,
        block,
        kernel,
        float(margin_daily),
        float(tol),
    )
    p = (1 + int(exceed)) / (n_boot + 1)
    return {"statistic": observed, "p_value": float(p), "n": n, "block": block}


def backtest_from_returns(asset_returns: pd.DataFrame, positions: pd.DataFrame,
                          cost_bps: float = 5.0, risk_free: float = 0.0,
                          rebalance_flags: pd.Series | None = None,
                          borrow_bps: float = 0.0,
                          rebalance_at: str = "interval_start") -> dict:
    """Compute a backtest using the Rust simulator."""
    from reflexive.research.backtest import (
        _assemble_backtest,
        _prepare_backtest,
    )

    r, rv, pv, flags, traded, cost_bps, borrow_bps, risk_free = (
        _prepare_backtest(
            asset_returns, positions, cost_bps, risk_free, rebalance_flags,
            borrow_bps, rebalance_at)
    )
    interval_end = rebalance_at == "interval_end"
    weights, returns, turnovers, fees, values = _native.simulate(
        np.ascontiguousarray(rv, dtype=np.float64),
        np.ascontiguousarray(pv, dtype=np.float64),
        np.ascontiguousarray(flags, dtype=np.bool_),
        np.ascontiguousarray(traded, dtype=np.bool_),
        float(cost_bps), float(borrow_bps), float(risk_free), interval_end,
    )
    observed_weights = [np.asarray(row, dtype=float) for row in weights]
    returns = np.asarray(returns, dtype=float).tolist()
    turnovers = np.asarray(turnovers, dtype=float).tolist()
    fees = np.asarray(fees, dtype=float).tolist()
    values = np.asarray(values, dtype=float).tolist()
    return _assemble_backtest(
        r, observed_weights, returns, turnovers, fees, values, risk_free,
        rebalance_at)


def next_status(status: str, event: str) -> str:
    """Advance a candidate status."""
    return str(_native.next_status(status, event))


_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _micros(value: datetime) -> int:
    return (value - _EPOCH) // timedelta(microseconds=1)


def _aware_utc(value, field):
    from datetime import UTC as _UTC
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{field} must be an ISO-8601 timestamp") from exc
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError(f"{field} requires an explicit UTC offset")
    return value.astimezone(_UTC)


def select_snapshots_asof(manifests, asof=None) -> list:
    """Select active snapshot manifests as of ``asof``."""
    items = list(manifests)
    cutoff = None if asof is None else _micros(_aware_utc(asof, "asof"))
    indices = _native.select_snapshots_asof(
        [_micros(m.generated_at) for m in items],
        [m.snapshot_id for m in items],
        [list(m.supersedes) for m in items],
        [None if m.window is None else (_micros(m.window[0]), _micros(m.window[1])) for m in items],
        cutoff,
    )
    return [items[i] for i in indices]


def axiom_transition_allowed(prev, to) -> bool:
    """Return whether an axiom status transition from ``prev`` to ``to`` is allowed."""
    return bool(_native.axiom_transition_allowed(prev, to))


def axiom_is_promotion(prev, to) -> bool:
    """Return whether an axiom status transition from ``prev`` to ``to`` is a promotion."""
    return bool(_native.axiom_is_promotion(prev, to))
