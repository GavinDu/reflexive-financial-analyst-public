"""Strict normalization of Nautilus order and per-execution reports.

One order may own multiple native fill events. The adapter preserves each
execution, then reconciles their quantity, VWAP, timestamps and commissions
against the final native order report before accounting consumes any fill.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd

from reflexive.research.nautilus_financial_receipts import require_native_fee


def _decimal(value: object, field: str, *, allow_zero: bool = False) -> Decimal:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"invalid native {field} type")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError(f"invalid native {field}") from exc
    if not number.is_finite() or (number < 0 if allow_zero else number <= 0):
        raise ValueError(f"invalid native {field}")
    return number



def _money(value: object, field: str) -> Decimal:
    text = str(value).strip()
    if text.endswith(" USD"):
        value = text[:-4]
    elif isinstance(value, str):
        raise ValueError(f"native {field} must be denominated in USD")
    return _decimal(value, field, allow_zero=True)


def _epoch_ns(value: object) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("Nautilus native fill timestamp must be exact UTC nanoseconds")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, pd.Timestamp):
        if pd.isna(value) or value.tzinfo is None:
            raise ValueError("Nautilus native fill timestamp requires aware clock")
        return int(value.tz_convert("UTC").value)
    raise TypeError("Nautilus native fill timestamp must be exact UTC nanoseconds")


def native_order_state_supported(order: pd.Series) -> bool:
    """Accept fully filled, partial, or terminal partial orders with real fills."""
    try:
        submitted = _decimal(order["quantity"], "submitted quantity")
        filled = _decimal(order["filled_qty"], "filled quantity", allow_zero=True)
    except (KeyError, TypeError, ValueError):
        return False
    if filled > submitted:
        return False
    status = order.get("status")
    if status == "FILLED":
        return filled == submitted
    return status in {"PARTIALLY_FILLED", "CANCELED", "REJECTED"} and (
        Decimal(0) < filled < submitted
    )


def normalize_native_execution_receipts(
    orders: pd.DataFrame,
    executions: pd.DataFrame,
    *,
    cost_bps: float,
) -> pd.DataFrame:
    """Return one immutable-in-practice row per native execution report.

    Order reports remain one row per client order. Fill reports may contain
    repeated client-order index values; each row must carry a unique trade_id.
    """
    if (
        not isinstance(orders, pd.DataFrame)
        or not isinstance(executions, pd.DataFrame)
        or not orders.columns.is_unique
        or not executions.columns.is_unique
        or not orders.index.is_unique
        or orders.index.hasnans
        or executions.index.hasnans
    ):
        raise RuntimeError("native order or per-execution report is incomplete")
    if orders.empty:
        if not executions.empty:
            raise ValueError("native executions exist without submitted orders")
        return pd.DataFrame(columns=[
            "trade_id", "client_order_id", "instrument_id", "side",
            "qty", "px", "ts_ns", "fee", "native_report_sequence",
        ])
    if not {
        "status", "quantity", "filled_qty", "avg_px", "ts_init", "ts_last",
        "side", "instrument_id", "commissions",
    }.issubset(orders.columns) or not {
        "instrument_id", "order_side", "last_qty", "last_px",
        "currency", "ts_event", "commission",
    }.issubset(executions.columns):
        raise RuntimeError("native order or per-execution report is incomplete")
    if len(orders) > 100_000 or len(executions) > 250_000:
        raise ValueError("native order/execution report exceeds reviewed bounds")

    execution_frame = executions.copy(deep=True)
    execution_frame["_rfa_report_sequence"] = range(len(execution_frame))
    duplicate_order_index = not executions.index.is_unique
    if (
        "trade_id" in executions.columns
        and (
            executions["trade_id"].isna().any()
            or not executions["trade_id"].is_unique
            or any(not str(x).strip() for x in executions["trade_id"])
        )
    ):
        raise ValueError("duplicate or missing native execution trade_id")
    if "trade_id" not in executions.columns and duplicate_order_index:
        raise ValueError("multi-fill native report requires unique trade_id per execution")
    if (
        "client_order_id" in executions.columns
        and (
            executions["client_order_id"].isna().any()
            or not executions["client_order_id"].astype(str).eq(
                executions.index.astype(str)
            ).all()
        )
    ):
        raise ValueError("native execution client-order identity mismatch")

    expected_ids: set[object] = set()
    order_specs: dict[object, tuple[Decimal, Decimal, str, str]] = {}
    for order_id, order in orders.iterrows():
        submitted = _decimal(order["quantity"], "submitted quantity")
        filled = _decimal(order["filled_qty"], "filled quantity", allow_zero=True)
        if filled > submitted:
            raise ValueError(f"native order {order_id} overfilled")
        status = order["status"]
        if status == "FILLED":
            if filled != submitted:
                raise ValueError(f"native FILLED order {order_id} has remaining quantity")
        elif status in {"PARTIALLY_FILLED", "CANCELED", "REJECTED"}:
            if not Decimal(0) < filled < submitted:
                raise ValueError(f"native {status} order {order_id} has invalid partial quantity")
        else:
            raise ValueError(f"unsupported native terminal/order state {status!r}")
        side = str(order["side"])
        instrument = str(order["instrument_id"])
        if side not in {"BUY", "SELL"} or not instrument:
            raise ValueError(f"native order {order_id} has invalid side/instrument")
        if filled > 0:
            expected_ids.add(order_id)
        order_specs[order_id] = (submitted, filled, side, instrument)

    execution_ids = set(executions.index)
    if execution_ids != expected_ids:
        raise ValueError("native execution receipts do not match positively filled orders")

    rows: list[dict] = []
    for order_id, (_submitted, expected_filled, side, instrument) in order_specs.items():
        if expected_filled == 0:
            continue
        group = execution_frame.loc[[order_id]]
        if isinstance(group, pd.Series):
            group = group.to_frame().T
        if group.empty:
            raise ValueError(f"native order {order_id} has no execution receipts")
        group = group.copy(deep=True)
        group["_ts_ns"] = [_epoch_ns(x) for x in group["ts_event"]]
        group = group.sort_values(
            ["_ts_ns", "_rfa_report_sequence"], kind="stable"
        )

        qty_total = Decimal(0)
        notional_total = Decimal(0)
        fee_total = Decimal(0)
        per_fill_fees: list[Decimal] = []
        order_init_ns = _epoch_ns(orders.loc[order_id, "ts_init"])
        order_last_ns = _epoch_ns(orders.loc[order_id, "ts_last"])
        if int(group["_ts_ns"].min()) < order_init_ns:
            raise ValueError(f"native execution preceded order initiation for {order_id}")
        for execution in group.to_dict(orient="records"):
            qty = _decimal(execution["last_qty"], "execution quantity")
            px = _decimal(execution["last_px"], "execution price")
            fee = _money(execution["commission"], "execution commission")
            if qty != qty.to_integral_value():
                raise ValueError("native equity execution quantity is not whole shares")
            if (str(execution["currency"]) != "USD"
                    or str(execution["order_side"]) != side
                    or str(execution["instrument_id"]) != instrument):
                raise ValueError(f"native execution/order identity mismatch for {order_id}")
            require_native_fee(qty, px, fee, cost_bps)
            qty_total += qty
            notional_total += qty * px
            fee_total += fee
            per_fill_fees.append(fee)
            rows.append({
                "trade_id": str(execution.get("trade_id", f"{order_id}:single")),
                "client_order_id": order_id,
                "instrument_id": instrument,
                "side": side,
                "qty": float(qty),
                "px": float(px),
                "ts_ns": int(execution["_ts_ns"]),
                "fee": float(fee),
                "native_report_sequence": int(execution["_rfa_report_sequence"]),
            })
        if qty_total != expected_filled:
            raise ValueError(f"native execution quantity sum differs from order {order_id}")
        avg_px = _decimal(orders.loc[order_id, "avg_px"], "order average price")
        weighted = notional_total / qty_total
        if abs(weighted - avg_px) > Decimal("0.00000001"):
            raise ValueError(f"native execution VWAP differs from order {order_id}")
        if max(group["_ts_ns"]) > order_last_ns:
            raise ValueError(f"native execution occurred after final order event for {order_id}")
        if orders.loc[order_id, "status"] == "FILLED" and max(group["_ts_ns"]) != order_last_ns:
            raise ValueError(f"native FILLED order timestamp differs from final execution for {order_id}")
        commissions = orders.loc[order_id, "commissions"]
        if not isinstance(commissions, (list, tuple)) or not commissions:
            raise ValueError(f"native order commission receipt missing for order {order_id}")
        reported_fees = [
            _money(value, "order commission")
            for value in commissions
        ]
        reported_total = sum(reported_fees, Decimal(0))
        if reported_total != fee_total:
            raise ValueError(f"native order commission total differs for order {order_id}")
        # Nautilus order reports aggregate commissions by currency, whereas
        # the execution report retains one commission per fill. If the native
        # order report also supplies per-fill entries, reconcile that multiset.
        if len(reported_fees) not in {1, len(per_fill_fees)}:
            raise ValueError(f"native order commission cardinality differs for order {order_id}")
        if len(reported_fees) > 1 and sorted(reported_fees) != sorted(per_fill_fees):
            raise ValueError(f"native per-fill commission receipts differ for order {order_id}")

    result = pd.DataFrame(rows, columns=[
        "trade_id", "client_order_id", "instrument_id", "side",
        "qty", "px", "ts_ns", "fee", "native_report_sequence",
    ])
    if result.empty:
        return result
    if result["trade_id"].isna().any() or not result["trade_id"].is_unique:
        raise ValueError("duplicate normalized native execution identity")
    return result.sort_values(
        ["ts_ns", "native_report_sequence"], kind="stable"
    ).reset_index(drop=True)


__all__ = ["native_order_state_supported", "normalize_native_execution_receipts"]
