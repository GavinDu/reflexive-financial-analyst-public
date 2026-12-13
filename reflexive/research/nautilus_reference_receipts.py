"""Opt-in audit of Nautilus reports against an exact whole-share reference.

This is not an order-submission adapter. End-of-session NAV is reconstructed
by the existing runner; only final native cash/positions are witnessed here.
"""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd

from .execution_schedule import build_reference_schedule

_MAX_CENTS = 10**12


def _number(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (str, int, float, Decimal, np.integer, np.floating)
    ):
        raise TypeError("reference receipts invalid numeric witness")
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("reference receipts invalid numeric witness") from exc
    if not number.is_finite() or not 0 <= number <= _MAX_CENTS:
        raise ValueError("reference receipts invalid numeric witness")
    return number


def _receipt_number(value):
    """Preserve the public malformed-receipt ValueError contract."""
    try:
        return _number(value)
    except TypeError as exc:
        raise ValueError(str(exc)) from exc


def _fee(value):
    if type(value) is not str or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)? USD", value):
        raise ValueError("reference receipts invalid USD commission")
    return _number(value[:-4])


def _epoch(value):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("reference receipts invalid clock")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, pd.Timestamp) and not pd.isna(value) and value.tzinfo is not None:
        return value.value
    raise ValueError("reference receipts invalid clock")


def _receipt_epoch(value):
    """Preserve public rejection of invalid clock witnesses."""
    try:
        return _epoch(value)
    except TypeError as exc:
        raise ValueError(str(exc)) from exc


def _frame(frame, required, count):
    if (not isinstance(frame, pd.DataFrame) or len(frame) != count
            or not frame.columns.is_unique or not frame.index.is_unique
            or frame.index.hasnans or (count and not required <= set(frame.columns))):
        raise ValueError("reference receipts missing or duplicate report rows")


def reconcile_nautilus_reference(*, report: dict, sessions, symbols, marks,
                                 targets_ppm, starting_cash_cents, cost_bps,
                                 reserved_cash_cents=0) -> dict:
    """Build expected orders independently and compare actual report claims.

    A one-cent fee discrepancy is a mismatch, not a rounding waiver. No
    provenance, intra-session order sequence, or parity certification follows
    from matching these aggregate receipts. The default runner remains unchanged.
    """
    reference = build_reference_schedule(
        sessions=sessions, symbols=symbols, marks=marks, targets_ppm=targets_ppm,
        starting_cash_cents=starting_cash_cents, cost_bps=cost_bps,
        reserved_cash_cents=reserved_cash_cents,
    )
    if (any("." in s for s in symbols) or any(
        max(row.nav_cents, row.cash_cents, *(p for _, p in row.marks_cents)) > _MAX_CENTS
        or (row.plan is not None and row.plan.opening_nav_cents > _MAX_CENTS)
        for row in reference.sessions
    )):
        raise ValueError("reference receipts unsupported native symbol or precision")
    expected = {
        (pd.Timestamp(row.session).value, order.symbol + ".SIM"): order
        for row in reference.sessions if row.plan is not None for order in row.plan.orders
    }
    if type(report) is not dict or report.get("native_account_reconciled") is not True:
        raise ValueError("reference receipts require reconciled account report")
    stats = report.get("stats")
    if (type(stats) is not dict or type(stats.get("total_orders")) is not int
            or stats["total_orders"] != len(expected)
            or type(report.get("n_trades")) is not int or report["n_trades"] != len(expected)):
        raise ValueError("reference receipts native order count mismatch")
    orders, fills = report.get("fills"), report.get("native_executions")
    _frame(orders, {"instrument_id", "status", "side", "quantity", "filled_qty", "avg_px", "commissions", "ts_init", "ts_last"}, len(expected))
    _frame(fills, {"instrument_id", "order_side", "last_qty", "last_px", "currency", "commission", "ts_event"}, len(expected))
    if set(orders.index) != set(fills.index):
        raise ValueError("reference receipts order/execution identity mismatch")
    seen = set()
    for order_id, order in orders.iterrows():
        fill = fills.loc[order_id]
        key = (_receipt_epoch(fill["ts_event"]), fill["instrument_id"])
        intent = expected.get(key)
        if intent is None or key in seen:
            raise ValueError("reference receipts unexpected or duplicate session order")
        seen.add(key)
        side = "BUY" if intent.signed_quantity > 0 else "SELL"
        qty, price, fee = abs(intent.signed_quantity), Decimal(intent.price_cents) / 100, Decimal(intent.fee_cents) / 100
        commissions = order["commissions"]
        if (order["status"] != "FILLED" or fill["currency"] != "USD"
                or order["instrument_id"] != key[1] or order["side"] != side or fill["order_side"] != side
                or _receipt_epoch(order["ts_init"]) != key[0] or _receipt_epoch(order["ts_last"]) != key[0]
                or any(_receipt_number(v) != qty for v in (order["quantity"], order["filled_qty"], fill["last_qty"]))
                or _receipt_number(order["avg_px"]) != price or _receipt_number(fill["last_px"]) != price
                or not isinstance(commissions, (list, tuple)) or len(commissions) != 1
                or _fee(commissions[0]) != fee or _fee(fill["commission"]) != fee):
            raise ValueError("reference receipts execution terms mismatch")
    final = reference.sessions[-1]
    cash = Decimal(final.cash_cents) / 100
    snapshot, positions = report.get("native_cash_snapshot"), report.get("native_positions_snapshot")
    if (type(snapshot) is not dict or type(positions) is not dict
            or set(positions) != set(symbols)
            or report.get("native_position_scope") != "registered_target_instruments"
            or report.get("native_position_unregistered_source_symbols") != []
            or any(_receipt_number(positions[s]) != q for s, q in final.shares)
            or any(_receipt_number(snapshot.get(k)) != cash for k in ("balance_total_usd", "balance_free_usd"))):
        raise ValueError("reference receipts final account mismatch")
    account = report.get("native_account_report")
    if (not isinstance(account, pd.DataFrame) or account.empty or not account.columns.is_unique
            or not {"currency", "total", "free"} <= set(account.columns)
            or not account["currency"].eq("USD").all()
            or any(_receipt_number(account[k].iloc[-1]) != cash for k in ("total", "free"))):
        raise ValueError("reference receipts final cash report mismatch")
    index = pd.DatetimeIndex(sessions)
    for name, cents in (("equity", [row.nav_cents for row in reference.sessions]),
                        ("native_fee_usd", [row.plan.total_fee_cents if row.plan else 0 for row in reference.sessions])):
        series = report.get(name)
        if (not isinstance(series, pd.Series) or not series.index.equals(index)
                or getattr(series.dtype, "kind", "") not in "iuf"
                or not np.allclose(series.to_numpy(dtype=float), np.array(cents) / 100, rtol=0., atol=1e-5)):
            raise ValueError(f"reference receipts {name} mismatch")
    return {
        "reference": reference, "modeled_reference_receipts_reconciled": True,
        "n_matched_orders": len(expected), "n_matched_modeled_nav_sessions": len(sessions),
        "final_native_account_matched": True, "native_session_account_snapshots_attested": False,
        "intrabar_order_sequence_attested": False, "settlement_attested": False,
        "source_truth_attested": False, "parity_certified": False,
        "broker_execution_allowed": False, "promotion_authorized": False,
    }
