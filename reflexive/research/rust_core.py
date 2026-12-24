"""Optional Rust core for the value path.

Uses ``rfa_core_native`` when built, otherwise falls back to the Python
reference formulas (same as ``papers.simulation``). Alignment matches
``portfolio_series`` in ``papers.simulation`` exactly. The fallback is
implemented inline so this module stays in the ``backtest`` group and
imports no paper-evaluator module.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

try:
    import rfa_core_native as _native
except ImportError:  # pragma: no cover - extension not built
    _native = None


def available() -> bool:
    return _native is not None


def _as_float64(frame: pd.DataFrame) -> np.ndarray:
    return np.ascontiguousarray(frame.to_numpy(dtype=float), dtype=np.float64)


def _as_1d(series: pd.Series) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(series, dtype=float), dtype=np.float64)


def _python_portfolio_series(weights: pd.DataFrame, close: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    w = weights.reindex(index=close.index, columns=close.columns).fillna(0.0)
    rets = close.pct_change(fill_method=None).fillna(0.0)
    held = w.shift(1).fillna(0.0)
    gross = (held * rets).sum(axis=1)
    turnover = held.diff().abs().sum(axis=1).fillna(held.abs().sum(axis=1))
    return gross, turnover


def portfolio_series(weights: pd.DataFrame, close: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Gross return and turnover; weights at a close earn the next session."""
    w = weights.reindex(index=close.index, columns=close.columns).fillna(0.0)
    if _native is not None:
        gross, turnover = _native.portfolio_series(_as_float64(w), _as_float64(close))
        return (
            pd.Series(np.asarray(gross, dtype=float), index=close.index),
            pd.Series(np.asarray(turnover, dtype=float), index=close.index),
        )
    return _python_portfolio_series(weights, close)


def holding_value(gross: pd.Series, turnover: pd.Series, cost_bps: float) -> pd.Series:
    """Total holding value after each session, start 1.0."""
    if _native is not None:
        net = _native.net_returns(_as_1d(gross), _as_1d(turnover), float(cost_bps))
        value = _native.value_path(np.ascontiguousarray(np.asarray(net, dtype=float), dtype=np.float64))
        return pd.Series(np.asarray(value, dtype=float), index=gross.index)
    net = gross - (cost_bps / 1e4) * turnover
    return (1.0 + net).cumprod()


def reallocation_log(value: pd.Series, turnover: pd.Series) -> pd.DataFrame:
    """Holding value right after each session that reallocated."""
    if _native is not None:
        rows = _native.reallocation_log(_as_1d(value), _as_1d(turnover))
        positions = [row[0] for row in rows]
        return pd.DataFrame(
            {
                "value": [row[1] for row in rows],
                "turnover": [row[2] for row in rows],
            },
            index=value.index[positions],
        )
    mask = turnover > 1e-12
    return pd.DataFrame({"value": value[mask], "turnover": turnover[mask]})


def max_drawdown(returns: list[float] | np.ndarray | pd.Series) -> float:
    """Maximum drawdown of a compounded return series."""
    r = np.asarray(returns, dtype=float)
    if not np.isfinite(r).all():
        raise ValueError("returns must contain only finite values")
    if len(r) == 0:
        return 0.0
    eq = np.cumprod(1.0 + r)
    if _native is not None:
        return float(_native.max_drawdown(_as_1d(pd.Series(eq))))
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    return float((eq / peak - 1.0).min())


def block_bootstrap_pvalue(
    diffs: Sequence[float], block: int = 21, n_boot: int = 2000, seed: int = 0
) -> dict:
    """One-sided p-value for mean(diffs) > 0 by a centred moving-block bootstrap."""
    from reflexive.research import selection_bias

    if _native is None:
        return selection_bias.block_bootstrap_pvalue(
            diffs, block=block, n_boot=n_boot, seed=seed
        )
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

    if _native is None:
        return selection_bias.paired_block_bootstrap_pvalue(
            x, y, statistic, block=block, n_boot=n_boot, seed=seed, tol=tol
        )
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
    """Compute a backtest using the Rust simulator when available."""
    from reflexive.research import backtest as backtest_module
    from reflexive.research.backtest import (
        _assemble_backtest,
        _prepare_backtest,
    )

    if _native is None:
        return backtest_module.backtest_from_returns(
            asset_returns, positions, cost_bps, risk_free, rebalance_flags,
            borrow_bps, rebalance_at)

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


_STATUS_RULES: dict[str, tuple[set[str], str]] = {
    "backtest": ({
        "candidate",
        "backtested",
    }, "backtested"),
    "request_approval": ({"backtested"}, "in_review"),
    "reject": ({"in_review"}, "rejected"),
    "promote": ({"in_review"}, "promoted"),
}
_STATUSES: tuple[str, ...] = (
    "candidate",
    "backtested",
    "in_review",
    "promoted",
    "rejected",
)


def _python_next_status(status: str, event: str) -> str:
    allowed, target = _STATUS_RULES.get(event, (set(), ""))
    if status not in _STATUSES or event not in _STATUS_RULES or status not in allowed:
        raise ValueError("invalid status transition")
    return target


def next_status(status: str, event: str) -> str:
    """Advance a candidate status according to the native or reference state machine."""
    if _native is not None:
        return str(_native.next_status(status, event))
    return _python_next_status(status, event)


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


def _python_select_snapshots_asof(manifests, asof=None) -> list:
    cutoff = _aware_utc(asof, "asof") if asof is not None else None
    known = [m for m in manifests if cutoff is None or m.generated_at <= cutoff]
    known.sort(key=lambda m: (m.generated_at, m.snapshot_id))
    superseded: set[str] = set()
    latest_for_window: dict = {}
    for manifest in known:
        superseded.update(manifest.supersedes)
        if manifest.window is not None:
            previous = latest_for_window.get(manifest.window)
            if previous is not None:
                superseded.add(previous.snapshot_id)
            latest_for_window[manifest.window] = manifest
    return [m for m in known if m.snapshot_id not in superseded]


def select_snapshots_asof(manifests, asof=None) -> list:
    """Select active snapshot manifests as of ``asof`` using native or reference logic."""
    if _native is None:
        return _python_select_snapshots_asof(manifests, asof)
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


def _python_axiom_transition_allowed(prev, to) -> bool:
    return (
        (prev is None and to == "shadow")
        or (prev == "shadow" and to == "probation")
        or (prev == "probation" and to == "active")
        or (to == "retired" and prev is not None)
        or (prev in ("probation", "active") and to == "shadow")
    )


def _python_axiom_is_promotion(prev, to) -> bool:
    return (
        (prev == "shadow" and to == "probation")
        or (prev == "probation" and to == "active")
    )


def axiom_transition_allowed(prev, to) -> bool:
    """Return whether an axiom status transition from ``prev`` to ``to`` is allowed."""
    if _native is not None:
        return bool(_native.axiom_transition_allowed(prev, to))
    return _python_axiom_transition_allowed(prev, to)


def axiom_is_promotion(prev, to) -> bool:
    """Return whether an axiom status transition from ``prev`` to ``to`` is a promotion."""
    if _native is not None:
        return bool(_native.axiom_is_promotion(prev, to))
    return _python_axiom_is_promotion(prev, to)
