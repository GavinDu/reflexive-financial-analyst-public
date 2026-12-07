"""Fail-closed final native report coverage; not native execution attestation."""

from __future__ import annotations

import pandas as pd


def _require_report_frames(orders: object, executions: object) -> None:
    """Distinguish invalid report object types from count/identity failures."""
    if not isinstance(orders, pd.DataFrame) or not isinstance(executions, pd.DataFrame):
        raise TypeError("native order and execution reports must both be present")


def require_execution_coverage(
    orders: object, executions: object, total_orders: int
) -> None:
    """Require explicit, matching reports even when no trades were submitted.

    The caller has already validated the native total and refused non-final
    orders. This guard does not permit a missing report to mean zero trades.
    """
    try:
        _require_report_frames(orders, executions)
    except TypeError as exc:
        raise RuntimeError(str(exc)) from exc
    if len(orders) != total_orders or len(executions) != total_orders:
        raise RuntimeError("native execution count does not match final order count")
    if total_orders == 0:
        return
    if (
        not orders.index.is_unique
        or orders.index.hasnans
        or not executions.index.is_unique
        or executions.index.hasnans
        or set(orders.index) != set(executions.index)
    ):
        raise RuntimeError(
            "native execution receipts do not map one-to-one to final orders"
        )
