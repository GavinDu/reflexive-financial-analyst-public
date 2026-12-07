"""Deterministic, research-only settlement ledger for native simulated fills.

Settlement dates are derived from the supplied observed session index, not an
exchange holiday calendar or custodian receipt. This ledger is deliberately
separate from Nautilus's immediate simulator cash account.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any

import numpy as np
import pandas as pd


def _decimal(value: object, field: str, *, positive: bool = False) -> Decimal:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"invalid settlement {field} type")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError(f"invalid settlement {field}") from exc
    if not number.is_finite() or (number <= 0 if positive else number < 0):
        raise ValueError(f"invalid settlement {field}")
    return number


def build_observed_session_settlement(
    fills: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    *,
    starting_cash_usd: float,
    settlement_lag_sessions: int = 1,
    prohibit_unsettled_sale_proceeds: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build per-fill settlement receipts and daily settled/unsettled cash.

    A BUY reserves settled cash immediately and becomes a pending debit until
    settlement. A SELL reduces inventory at trade time but its proceeds remain
    unavailable until the settlement session. The supplied session index is a
    deterministic synthetic calendar only; it is not venue-calendar evidence.
    """
    if (
        not isinstance(sessions, pd.DatetimeIndex)
        or sessions.empty
        or sessions.hasnans
        or not sessions.is_unique
        or not sessions.is_monotonic_increasing
    ):
        raise ValueError("settlement requires ordered unique observed sessions")
    if (
        type(settlement_lag_sessions) is not int
        or not 0 <= settlement_lag_sessions <= 10
        or type(prohibit_unsettled_sale_proceeds) is not bool
        or type(starting_cash_usd) not in (int, float)
        or not np.isfinite(starting_cash_usd)
        or starting_cash_usd < 0
    ):
        raise ValueError("invalid synthetic settlement policy or opening cash")

    if not isinstance(fills, pd.DataFrame) or not fills.columns.is_unique:
        raise ValueError("settlement requires a typed native fill ledger")
    required = {
        "trade_id", "client_order_id", "instrument_id", "side",
        "qty", "px", "fee", "ts_ns",
    }
    if not required.issubset(fills.columns):
        raise ValueError("settlement native fill ledger is incomplete")
    if len(fills) > 250_000:
        raise ValueError("settlement fill ledger exceeds reviewed bound")
    if fills["trade_id"].isna().any() or not fills["trade_id"].is_unique:
        raise ValueError("duplicate or missing native execution identity")
    if fills["client_order_id"].isna().any():
        raise ValueError("missing native client order identity")

    days = (
        sessions.tz_convert("UTC").tz_localize(None).normalize()
        if sessions.tz is not None else sessions.normalize()
    )
    if not days.is_unique:
        raise ValueError("settlement session labels collapse to duplicate UTC days")

    rows: list[dict[str, Any]] = []
    for record in fills.to_dict(orient="records"):
        side = record["side"]
        if side not in ("BUY", "SELL"):
            raise ValueError("settlement fill has unknown order side")
        qty = _decimal(record["qty"], "quantity", positive=True)
        px = _decimal(record["px"], "price", positive=True)
        fee = _decimal(record["fee"], "fee")
        if qty != qty.to_integral_value():
            raise ValueError("equity settlement requires whole-share fill quantities")
        ts_ns = record["ts_ns"]
        if type(ts_ns) is not int and not isinstance(ts_ns, np.integer):
            raise ValueError("settlement fill timestamp must be integer UTC nanoseconds")
        ts = pd.Timestamp(int(ts_ns), unit="ns", tz="UTC")
        trade_day = ts.tz_localize(None).normalize()
        pos = int(days.get_indexer([trade_day])[0])
        if pos < 0:
            raise ValueError("settlement fill is outside observed session index")
        settle_pos = pos + settlement_lag_sessions
        settle_day = days[settle_pos] if settle_pos < len(days) else pd.NaT
        gross = qty * px
        cash_delta = -(gross + fee) if side == "BUY" else gross - fee
        rows.append({
            "trade_id": str(record["trade_id"]),
            "client_order_id": str(record["client_order_id"]),
            "instrument_id": str(record["instrument_id"]),
            "side": side,
            "quantity": float(qty),
            "price_usd": float(px),
            "fee_usd": float(fee),
            "trade_at": ts,
            "trade_session": days[pos],
            "settlement_session": settle_day,
            "cash_delta_usd": float(cash_delta),
            "settlement_status": "PENDING" if pd.isna(settle_day) else "SCHEDULED",
            **(
                {"native_report_sequence": int(record["native_report_sequence"])}
                if "native_report_sequence" in record else {}
            ),
        })

    receipts = pd.DataFrame(rows)
    if not receipts.empty:
        sort_columns = ["trade_at"]
        sort_columns.append(
            "native_report_sequence"
            if "native_report_sequence" in receipts.columns else "trade_id"
        )
        receipts = receipts.sort_values(sort_columns, kind="stable").reset_index(drop=True)

    settled = Decimal(str(starting_cash_usd))
    pending: list[dict[str, Any]] = []
    daily: list[dict[str, Any]] = []
    for day in days:
        # Settlement occurs before the new session's fills.
        remaining = []
        for item in pending:
            if not pd.isna(item["settlement_session"]) and item["settlement_session"] <= day:
                settled += item["cash_delta"]
                item["settlement_status"] = "SETTLED"
            else:
                remaining.append(item)
        pending = remaining

        todays = receipts.loc[receipts["trade_session"].eq(day)] if not receipts.empty else receipts
        for item in todays.to_dict(orient="records"):
            delta = Decimal(str(item["cash_delta_usd"]))
            pending_buys = sum(
                (-x["cash_delta"] for x in pending if x["cash_delta"] < 0),
                Decimal(0),
            )
            pending_sale_credits = sum(
                (x["cash_delta"] for x in pending if x["cash_delta"] > 0),
                Decimal(0),
            )
            available = settled - pending_buys
            if not prohibit_unsettled_sale_proceeds:
                available += pending_sale_credits
            if delta < 0 and available + delta < Decimal("-0.00000001"):
                raise ValueError(
                    "buy fill would consume unavailable settled cash; "
                    "unsettled sale proceeds are not reusable"
                )
            scheduled = {
                "trade_id": item["trade_id"],
                "cash_delta": delta,
                "settlement_session": item["settlement_session"],
                "settlement_status": item["settlement_status"],
            }
            if settlement_lag_sessions == 0:
                settled += delta
                scheduled["settlement_status"] = "SETTLED"
            else:
                pending.append(scheduled)

        pending_buy_debits = sum(
            (-x["cash_delta"] for x in pending if x["cash_delta"] < 0),
            Decimal(0),
        )
        unsettled_net = sum((x["cash_delta"] for x in pending), Decimal(0))
        pending_sale_credits = sum(
            (x["cash_delta"] for x in pending if x["cash_delta"] > 0),
            Decimal(0),
        )
        available = settled - pending_buy_debits
        if not prohibit_unsettled_sale_proceeds:
            available += pending_sale_credits
        total = settled + unsettled_net
        if min(settled, available, total) < Decimal("-0.00000001"):
            raise ValueError("synthetic settlement cash ledger became negative")
        daily.append({
            "session": day,
            "settled_cash_usd": float(settled),
            "unsettled_cash_net_usd": float(unsettled_net),
            "pending_buy_payables_usd": float(pending_buy_debits),
            "pending_sale_receivables_usd": float(pending_sale_credits),
            "available_cash_usd": float(available),
            "total_cash_usd": float(total),
            "pending_settlement_count": len(pending),
        })

    final_states = {x["trade_id"]: x["settlement_status"] for x in pending}
    if not receipts.empty:
        receipts["settlement_status"] = receipts["trade_id"].map(
            lambda trade_id: final_states.get(trade_id, "SETTLED")
        )
    daily_frame = pd.DataFrame(daily).set_index("session")
    daily_frame.index = sessions
    return daily_frame, receipts


__all__ = ["build_observed_session_settlement"]
