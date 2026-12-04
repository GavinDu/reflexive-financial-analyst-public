"""Independent, research-only paper-order exposure checks.

Validate modeled buy cash and sell inventory AGAINST already-open orders.
This is not a broker connection or a trusted source of holdings/quotes.
All order plans remain unexecutable until separate external authorization.
"""
from __future__ import annotations

import math
from copy import deepcopy


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("numeric ledger evidence is required")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("nonfinite ledger evidence")
    return number


def apply(doc: dict) -> dict:
    out = deepcopy(doc)
    plan = doc.get("order_plan") or {}
    orders = plan.get("orders") or []
    reasons: list[str] = []
    if plan.get("mode") != "paper_only" or plan.get("status") != "candidate_paper_only":
        reasons.append("order_plan_not_ready")
    if (doc.get("gate") or {}).get("act") is not True:
        reasons.append("strategic_gate_did_not_pass")
    if not isinstance(orders, list) or not orders:
        reasons.append("no_order_candidates")
        orders = []

    book = doc.get("book") or {}
    cash = 0.0
    positions: dict[str, dict] = {}
    try:
        total = _number(book["total_market_value"])
        if total <= 0 or not isinstance(book["positions"], list):
            raise ValueError("invalid portfolio notional or holdings")
        for position in book["positions"]:
            if not isinstance(position, dict):
                raise TypeError("malformed holding")
            symbol = position.get("ticker")
            if not isinstance(symbol, str) or not symbol or symbol in positions:
                raise ValueError("missing or duplicate holding ticker")
            positions[symbol] = position
        if not positions:
            raise ValueError("empty holdings")
        # Do not trust a NAV headline or only the CASH row. The independent
        # gate must read and validate every materialized asset, even if the
        # proposed order does not touch it.
        components = []
        for symbol, position in positions.items():
            market_value = _number(position["market_value"])
            if market_value < 0:
                raise ValueError("negative or invalid holding market value")
            if symbol != "CASH":
                qty = _number(position["quantity"])
                if qty < 0:
                    raise ValueError("negative holding quantity")
            components.append(market_value)
        try:
            materialized_nav = math.fsum(components)
        except OverflowError as exc:
            raise ValueError("portfolio value overflow") from exc
        # The research screen accepts only floating-roundoff disparity,
        # NOT a percentage-wide allowance or unaccounted financing.
        nav_tolerance = math.ulp(max(total, materialized_nav)) * max(
            2, len(positions) + 1)
        if (not math.isfinite(materialized_nav)
                or not math.isfinite(nav_tolerance)
                or abs(total - materialized_nav) > nav_tolerance):
            raise ValueError("reported NAV does not reconcile to holdings")
        floor = _number(((doc.get("policy") or {}).get("constraints") or {}).get(
            "cash_floor", 0.0))
        if not 0 <= floor <= 1:
            raise ValueError("invalid cash floor")
        available_cash = _number(
            (positions.get("CASH") or {}).get("market_value", 0.0))
        if available_cash < 0 or available_cash > total:
            raise ValueError("unreconciled available cash")
        cash = max(0.0, available_cash - total * floor)
    except (ValueError, KeyError, TypeError, OverflowError):
        reasons.append("invalid_paper_book_or_cash_policy")

    pending_cash = 0.0
    pending_gross = 0.0
    pending_sell: dict[str, float] = {}
    pending_symbols: set[str] = set()
    # Omitted inventory means no open orders in this research fixture.
    # An explicitly supplied but malformed inventory is NOT equivalent to [].
    existing_orders = doc.get("open_orders", [])
    if not isinstance(existing_orders, list):
        existing_orders = []
        reasons.append("malformed_open_order_ledger")
    for old in existing_orders:
        try:
            if not isinstance(old, dict):
                raise TypeError("malformed pending order")
            sym, side = old["symbol"], old["side"]
            qty = _number(old["remaining_quantity"])
            price = _number(old["limit_price"])
            notional = qty * price
            if (not isinstance(sym, str) or not sym or sym == "CASH"
                    or side not in ("BUY", "SELL") or qty < 0 or price <= 0
                    or not math.isfinite(notional)
                    or (qty > 0 and notional == 0)):
                raise ValueError("malformed pending economics")
            if qty > 0:
                pending_symbols.add(sym)
                if side == "BUY":
                    pending_gross += notional
                    try:
                        bps = _number(old["commission_bps"])
                        if not 0 <= bps <= 1000:
                            raise ValueError("invalid pending commission")
                        required = notional * (1 + bps / 10000)
                        if not math.isfinite(required):
                            raise ValueError("overflowed pending buy")
                        pending_cash += required
                    except (KeyError, TypeError, ValueError, OverflowError):
                        pending_cash += notional
                        reasons.append("missing_or_invalid_pending_buy_commission")
                else:
                    pending_sell[sym] = pending_sell.get(sym, 0.0) + qty
        except (ValueError, KeyError, TypeError, OverflowError):
            reasons.append("malformed_open_order_ledger")
    if not math.isfinite(pending_cash):
        reasons.append("malformed_open_order_ledger")
    elif pending_cash > cash:
        reasons.append("pending_buy_reservations_exceed_cash")
    # Global outstanding inventory must be valid even when the candidate
    # order concerns a different instrument. Do not silently approve an
    # already-oversold book merely because a new ticket is sell-only.
    for sym, reserved in pending_sell.items():
        try:
            available = _number(positions[sym]["quantity"])
            if reserved > available or available < 0 or not math.isfinite(reserved):
                reasons.append("pending_sells_exceed_inventory")
        except (KeyError, TypeError, ValueError, OverflowError):
            reasons.append("pending_sells_exceed_inventory")
    cash = max(0.0, cash - pending_cash) if math.isfinite(pending_cash) else 0.0

    spent = 0.0
    spent_gross = 0.0
    sells: dict[str, float] = {}
    ids: set[str] = set()
    for order in orders:
        try:
            if not isinstance(order, dict):
                raise TypeError("malformed plan order")
            sym, side, order_id = order["symbol"], order["side"], order["order_id"]
            qty, px = _number(order["quantity"]), _number(order["limit_price"])
            notional = qty * px
            if (not isinstance(order_id, str) or not order_id
                    or not isinstance(sym, str) or not sym or sym == "CASH"
                    or side not in ("BUY", "SELL") or qty <= 0 or px <= 0
                    or not math.isfinite(notional) or notional == 0):
                reasons.append("invalid_order")
                continue
            if order_id in ids:
                reasons.append("duplicate_order_id")
            ids.add(order_id)
            if sym in pending_symbols:
                reasons.append("unreconciled_existing_open_order")
            if side == "BUY":
                spent_gross += notional
                try:
                    bps = _number(order["commission_bps"])
                    if not 0 <= bps <= 1000:
                        raise ValueError("invalid buy commission")
                    required = notional * (1 + bps / 10000)
                    if not math.isfinite(required):
                        raise ValueError("overflowed buy obligation")
                    spent += required
                except (KeyError, TypeError, ValueError, OverflowError):
                    spent += notional
                    reasons.append("missing_or_invalid_buy_commission")
            else:
                sells[sym] = sells.get(sym, 0.0) + qty
            if order.get("estimated_fill_probability") is not None:
                reasons.append("unvalidated_fill_probability")
        except (KeyError, ValueError, TypeError, OverflowError):
            reasons.append("malformed_order")

    if not math.isfinite(spent):
        reasons.append("invalid_order_notional")
    elif spent > cash:
        reasons.append("cash_reservation_exceeded")
    for sym, qty in sells.items():
        try:
            available = _number(positions[sym]["quantity"])
            prior_reserved = pending_sell.get(sym, 0.0)
            if (available < 0 or not math.isfinite(prior_reserved)
                    or qty + prior_reserved > available):
                reasons.append("sellable_quantity_exceeded")
        except (KeyError, TypeError, ValueError, OverflowError):
            reasons.append("sellable_quantity_exceeded")
    if plan.get("blocked"):
        reasons.append("some_targets_unplanned")

    out["execution_gate"] = {
        "paper_plan_valid": not reasons,
        "broker_execution_allowed": False,
        "reason_codes": sorted(set(reasons)) or ["paper_safety_checks_passed"],
        # Gross labels are presentation-only; guards use unrounded all-in cash.
        "reserved_buy_notional": (round(spent_gross, 2)
                                  if math.isfinite(spent_gross) else None),
        "reserved_buy_cash_with_commission": (spent if math.isfinite(spent) else None),
        "available_uncommitted_cash": round(cash, 2),
        "pending_buy_notional": (round(pending_gross, 2)
                                 if math.isfinite(pending_gross) else None),
        "pending_buy_cash_with_commission": (
            pending_cash if math.isfinite(pending_cash) else None),
    }
    return out
