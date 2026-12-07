"""Fail-closed native order-to-execution report coverage.

The legacy public helper accepts one-to-one report frames. Native v2 reports
with a cumulative filled_qty column use one-to-many order-to-execution coverage.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation

import pandas as pd


def _require_report_frames(orders: object, executions: object) -> None:
    if not isinstance(orders, pd.DataFrame) or not isinstance(executions, pd.DataFrame):
        raise TypeError("native order and execution reports must both be present")


def require_execution_coverage(
    orders: object, executions: object, total_orders: int
) -> None:
    """Require all native executions to map to their submitted order receipts."""
    try:
        _require_report_frames(orders, executions)
    except TypeError as exc:
        raise RuntimeError(str(exc)) from exc
    if (
        isinstance(total_orders, bool)
        or not isinstance(total_orders, int)
        or total_orders < 0
        or len(orders) != total_orders
        or not orders.index.is_unique
        or orders.index.hasnans
        or executions.index.hasnans
    ):
        raise RuntimeError("native order/execution report count does not match or identity is invalid")

    # Retain the original public one-to-one contract for generic legacy frames.
    # Real Nautilus v2 order reports include filled_qty and take the multi-fill
    # path below.
    if "filled_qty" not in orders.columns:
        if (
            len(executions) != total_orders
            or not executions.index.is_unique
            or set(executions.index) != set(orders.index)
        ):
            raise RuntimeError("native report count does not match one-to-one order identities")
        return

    expected = set()
    for order_id, value in orders["filled_qty"].items():
        try:
            qty = Decimal(str(value))
        except (InvalidOperation, TypeError, ValueError) as exc:
            raise RuntimeError("native filled quantity is invalid") from exc
        if not qty.is_finite() or qty < 0:
            raise RuntimeError("native filled quantity is invalid")
        if qty > 0:
            expected.add(order_id)
    actual = set(executions.index)
    if actual != expected:
        raise RuntimeError(
            "native execution receipts do not map to every and only positively filled order"
        )
    if not executions.empty and "trade_id" in executions.columns:
        if (executions["trade_id"].isna().any()
                or not executions["trade_id"].is_unique):
            raise RuntimeError("native execution trade identities are duplicate or missing")
    elif not executions.index.is_unique:
        raise RuntimeError("multi-fill native reports require unique trade_id values")
    counts = executions.groupby(level=0, sort=False).size()
    if any(counts.get(order_id, 0) < 1 for order_id in expected):
        raise RuntimeError("native order is missing its individual execution receipts")
