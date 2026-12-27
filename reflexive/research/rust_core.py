"""Adapters from frames and records to the Rust core (``rfa_core``).

The callers still run their own Python versions of these rules. Each one moves over to
the core in a later change, and this module goes when the last one has.
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from rfa_core import native as _native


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
