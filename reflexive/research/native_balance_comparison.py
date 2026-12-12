"""Final common-mark balance-sheet difference, not causal fill attribution."""
from __future__ import annotations

import math

import pandas as pd


def _number(value: object, name: str, *, positive: bool = False) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"native balance comparison invalid {name}")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"native balance comparison invalid {name}") from exc
    if not math.isfinite(result) or result < 0 or (positive and result == 0):
        raise ValueError(f"native balance comparison invalid {name}")
    return result


def _equal(actual: float, expected: float, name: str) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-6):
        raise ValueError(f"native balance comparison {name} does not reconcile")


def compare_native_final_balances(
    close: pd.DataFrame, vectorbt: dict, nautilus: dict, *,
    target_symbols: tuple[str, ...], starting_cash: float,
) -> dict:
    """Reconcile both final model accounts at identical source close marks.

    The existing adapters reconcile their own order records before supplying
    these summaries. Missing summaries remain explicitly unavailable. This
    function never certifies the source of the native claims or their causes.
    """
    v = vectorbt.get("modeled_native_account")
    n_checked = nautilus.get("native_account_reconciled") is True
    v_checked = isinstance(v, dict) and v.get("modeled_native_account_reconciled") is True
    if not (v_checked and n_checked):
        return {"status": "not_reported", "parity_certified": False,
                "causal_attribution_verified": False, "broker_execution_allowed": False}
    start = _number(starting_cash, "starting cash", positive=True)
    if (not isinstance(close, pd.DataFrame) or close.empty
            or not isinstance(close.index, pd.DatetimeIndex)
            or close.index.hasnans or not close.index.is_unique
            or not close.index.is_monotonic_increasing or not close.columns.is_unique
            or any(type(s) is not str for s in close.columns)
            or type(target_symbols) is not tuple or not target_symbols
            or any(type(s) is not str for s in target_symbols)
            or len(set(target_symbols)) != len(target_symbols)
            or not set(target_symbols) <= set(close.columns)):
        raise ValueError("native balance comparison invalid source universe or sessions")
    universe = tuple(close.columns)
    if any(getattr(dtype, "kind", "") not in "iuf" for dtype in close.dtypes):
        raise ValueError("native balance comparison invalid price types")
    marks = {s: _number(float(close[s].iloc[-1]), "close price", positive=True) for s in universe}
    expected_unregistered = [s for s in universe if s not in target_symbols]
    vp = v.get("final_position_quantities")
    native_snapshot = nautilus.get("native_positions_snapshot")
    nc = nautilus.get("native_cash_snapshot")
    if (not isinstance(vp, dict) or set(vp) != set(universe)
            or not isinstance(native_snapshot, dict) or set(native_snapshot) != set(target_symbols)
            or not isinstance(nc, dict)
            or nautilus.get("native_position_scope") != "registered_target_instruments"
            or nautilus.get("native_position_unregistered_source_symbols") != expected_unregistered):
        raise ValueError("native balance comparison invalid position scope")
    vector_cash = _number(v.get("final_cash_usd"), "VectorBT cash")
    native_cash = _number(nc.get("balance_total_usd"), "Nautilus cash")
    vector_positions = {s: _number(vp[s], "VectorBT shares") for s in universe}
    # Unregistered source symbols are excluded by the Nautilus account scope;
    # do not label these modeled zero values as witnessed native positions.
    native_positions = {s: _number(native_snapshot[s], "Nautilus shares") if s in native_snapshot else 0.0 for s in universe}
    if any(not q.is_integer() for q in native_positions.values()):
        raise ValueError("native balance comparison invalid whole-share Nautilus position")
    for name, report, scale in (("VectorBT", vectorbt, start), ("Nautilus", nautilus, 1.0)):
        nav = report.get("equity")
        if (not isinstance(nav, pd.Series) or not nav.index.equals(close.index)
                or getattr(nav.dtype, "kind", "") not in "iuf"):
            raise ValueError("native balance comparison invalid equity sessions")
        _equal(_number(float(nav.iloc[0]), name + " opening NAV", positive=True) * scale, start, name + " opening NAV")
    vector_nav = _number(v.get("final_nav_usd"), "VectorBT final NAV", positive=True)
    native_nav = _number(float(nautilus["equity"].iloc[-1]), "Nautilus final NAV", positive=True)
    _equal(_number(float(vectorbt["equity"].iloc[-1]), "VectorBT equity", positive=True) * start,
           vector_nav, "VectorBT final NAV")
    vmark = {s: vector_positions[s] * marks[s] for s in universe}
    nmark = {s: native_positions[s] * marks[s] for s in universe}
    if not all(math.isfinite(x) for x in (*vmark.values(), *nmark.values())):
        raise ValueError("native balance comparison nonfinite marked holdings")
    _equal(math.fsum([vector_cash, *vmark.values()]), vector_nav, "VectorBT marked balance")
    # The native adapter allows each of report-vs-snapshot and
    # report-vs-ledger cash witnesses to differ by one cent. Keep their
    # possible combined residual visible instead of silently zeroing it.
    native_balance_residual = native_nav - math.fsum([native_cash, *nmark.values()])
    if abs(native_balance_residual) > 0.02 + 1e-6:
        raise ValueError("native balance comparison Nautilus marked balance does not reconcile")
    cash_gap = vector_cash - native_cash
    holding_gaps = {s: vmark[s] - nmark[s] for s in universe}
    total = math.fsum([cash_gap, *holding_gaps.values()])
    nav_gap = vector_nav - native_nav
    residual = nav_gap - total
    vector_balance_residual = vector_nav - math.fsum([vector_cash, *vmark.values()])
    _equal(residual, vector_balance_residual - native_balance_residual, "NAV difference")
    return {
        "status": "modeled_final_balance_decomposed",
        "direction": "vectorbt_minus_nautilus",
        "vectorbt_final_nav_usd": vector_nav,
        "nautilus_final_nav_usd": native_nav,
        "cash_difference_usd": cash_gap,
        "marked_holding_differences_usd": holding_gaps,
        "nav_difference_usd": nav_gap,
        "arithmetic_residual_usd": residual,
        "vectorbt_marked_balance_residual_usd": vector_balance_residual,
        "nautilus_marked_balance_residual_usd": native_balance_residual,
        "nautilus_unregistered_source_symbols": expected_unregistered,
        "fees_already_reflected_in_cash": True,
        "parity_certified": False,
        "causal_attribution_verified": False,
        "broker_execution_allowed": False,
    }
