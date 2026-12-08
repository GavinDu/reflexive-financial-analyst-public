"""Independent, research-only last-hop check for modeled paper limit ladders.

A candidate paper plan is NOT a broker instruction or an authorization.
Existing outstanding orders are untrusted inventory and must be accounted for
before describing cash and sellable quantity as available.
"""

from __future__ import annotations

import math
from copy import deepcopy

from rfa.gate import apply as recompute_advisory_gate
from rfa.orders import apply as independently_generate_plan


def _finite_number(value: object) -> float:
    """No boolean, string, nonfinite, overflow or implicit numeric coercion."""
    if type(value) not in (int, float):
        raise ValueError("paper execution quantities must be strictly numeric")
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("invalid paper execution number") from exc
    if not math.isfinite(number):
        raise ValueError("nonfinite paper execution number")
    return number


def _existing_reservations(
    doc: dict,
    positions: dict[str, dict],
) -> tuple[float, dict[str, float], bool]:
    """Local worst-case reservations; no claims of broker-reconciled inventory."""
    raw = doc.get("open_orders", [])
    if not isinstance(raw, list):
        raise TypeError("existing order inventory must be a list")
    if len(raw) > 1000:
        raise ValueError("existing order inventory exceeds limit")
    buy_notional = 0.0
    sell_quantity: dict[str, float] = {}
    outstanding = False
    for pending in raw:
        if not isinstance(pending, dict):
            raise TypeError("existing order must be a mapping")
        symbol, side = pending.get("symbol"), pending.get("side")
        if (
            type(symbol) is not str
            or symbol == "CASH"
            or symbol not in positions
            or side not in ("BUY", "SELL")
        ):
            raise ValueError("existing order instrument/side unsupported")
        qty = _finite_number(pending["remaining_quantity"])
        price = _finite_number(pending["limit_price"])
        if qty < 0 or price <= 0:
            raise ValueError("invalid existing order size/price")
        notional = qty * price
        if not math.isfinite(notional):
            raise ValueError("existing order notional overflow")
        if qty > 0:
            outstanding = True
            if side == "BUY":
                buy_notional += notional
            else:
                sell_quantity[symbol] = sell_quantity.get(symbol, 0.0) + qty
        if not math.isfinite(buy_notional):
            raise ValueError("existing buy reservation overflow")
        if any(not math.isfinite(x) for x in sell_quantity.values()):
            raise ValueError("existing sell reservation overflow")
    return buy_notional, sell_quantity, outstanding


def apply(doc: dict) -> dict:
    """Recompute local paper checks; ALL outputs are non-authorizing."""
    if not isinstance(doc, dict):
        raise TypeError("paper execution screen requires a document mapping")
    out = deepcopy(doc)
    plan = doc.get("order_plan") or {}
    reasons: list[str] = []
    if not isinstance(plan, dict):
        plan = {}
        reasons.append("malformed_order_plan")
    orders = plan.get("orders") or []
    if not isinstance(orders, list) or len(orders) > 1000:
        orders = []
        reasons.append("malformed_order_plan")
    if plan.get("mode") != "paper_only" or plan.get("status") != "candidate_paper_only":
        reasons.append("order_plan_not_ready")
    if plan.get("execution_mode") != "PAPER_TRADING":
        reasons.append("execution_mode_not_explicit_paper")

    # Neither a serialized gate nor an optimistic planner status establishes
    # budget compliance. Always recompute both on the exact same input.
    try:
        fresh_gate = recompute_advisory_gate(doc)["gate"]
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, AttributeError):
        fresh_gate = {
            "act": False,
            "research_risk_screen_passed": False,
            "new_risk_authorized": False,
            "broker_execution_allowed": False,
            "reason_codes": ["missing_or_invalid_final_target_evidence"],
        }
        reasons.append("independent_final_target_gate_recomputation_failed")
    out["gate"] = fresh_gate
    out["broker_execution_allowed"] = False
    out["new_risk_authorized"] = False
    if not fresh_gate.get("research_risk_screen_passed"):
        reasons.append("independent_final_target_gate_did_not_pass")
    if not orders:
        reasons.append("no_order_candidates")
    try:
        canonical = independently_generate_plan(doc)["order_plan"]
        if plan != canonical:
            reasons.append("order_intents_not_canonical")
    except (
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        ZeroDivisionError,
        AttributeError,
        IndexError,
    ):
        reasons.append("paper_plan_recomputation_failed")

    cash = 0.0
    positions: dict[str, dict] = {}
    try:
        book = doc["book"]
        inventory = book["positions"]
        if not isinstance(inventory, list) or not inventory:
            raise ValueError("missing holdings")
        for row in inventory:
            if (
                not isinstance(row, dict)
                or type(row.get("ticker")) is not str
                or row["ticker"] in positions
            ):
                raise ValueError("malformed or duplicate holdings")
            positions[row["ticker"]] = row
        total = _finite_number(book["total_market_value"])
        policy = doc["policy"]
        floor = _finite_number((policy.get("constraints") or {}).get("cash_floor", 0))
        actual_cash = _finite_number(positions["CASH"]["market_value"])
        cash = actual_cash - total * floor
        if (
            total <= 0
            or not 0 <= floor <= 1
            or actual_cash < 0
            or not math.isfinite(cash)
            or cash < 0
        ):
            raise ValueError("unfunded cash")
    except (KeyError, ValueError, TypeError, OverflowError, AttributeError):
        reasons.append("invalid_or_negative_uncommitted_cash")
        cash = 0.0

    pending_buy = 0.0
    pending_sell: dict[str, float] = {}
    pending_inventory_invalid = False
    try:
        pending_buy, pending_sell, has_pending = _existing_reservations(doc, positions)
        if pending_buy > cash + 1e-8:
            reasons.append("existing_buy_reservations_exceed_cash")
        # Without independent broker ACK/cancel receipts and a fresh book,
        # never label any new paper intent valid alongside existing live intents.
        if has_pending:
            reasons.append("existing_open_orders_require_reconciliation")
        for symbol, reserved in pending_sell.items():
            owned = _finite_number(positions[symbol]["quantity"])
            if owned < 0 or reserved > owned + 1e-8:
                reasons.append("existing_sell_reservation_exceeds_inventory")
    except (KeyError, ValueError, TypeError, OverflowError):
        reasons.append("malformed_existing_open_order_inventory")
        pending_buy, pending_sell = 0.0, {}
        pending_inventory_invalid = True
    # Unknown pending commitments mean zero *verified* uncommitted cash.
    # Reporting a positive number here would understate model risk even though
    # the plan itself has been blocked.
    remaining_cash = 0.0 if pending_inventory_invalid else cash - pending_buy
    if not math.isfinite(remaining_cash):
        reasons.append("invalid_or_negative_uncommitted_cash")
        remaining_cash = 0.0
    remaining_cash = max(0.0, remaining_cash)

    spent = 0.0
    new_sells: dict[str, float] = {}
    ids: set[str] = set()
    for order in orders:
        try:
            if not isinstance(order, dict):
                raise TypeError("order must be a mapping")
            symbol, side, order_id = (order["symbol"], order["side"], order["order_id"])
            if (
                type(symbol) is not str
                or symbol not in positions
                or symbol == "CASH"
                or side not in ("BUY", "SELL")
                or type(order_id) is not str
                or not order_id
            ):
                raise ValueError("unknown order symbol, side or id")
            qty, px = (
                _finite_number(order["quantity"]),
                _finite_number(order["limit_price"]),
            )
            if order_id in ids:
                reasons.append("duplicate_order_id")
            ids.add(order_id)
            notional = qty * px
            if qty <= 0 or px <= 0 or not math.isfinite(notional):
                reasons.append("invalid_order")
                continue
            if side == "BUY":
                spent += notional
            else:
                new_sells[symbol] = new_sells.get(symbol, 0.0) + qty
            if order.get("estimated_fill_probability") is not None:
                reasons.append("unvalidated_fill_probability")
        except (KeyError, ValueError, TypeError, OverflowError):
            reasons.append("malformed_order")
    if not math.isfinite(spent) or spent > remaining_cash + 0.011:
        reasons.append("cash_reservation_exceeded")
    for symbol in set(new_sells) | set(pending_sell):
        try:
            owned = _finite_number(positions[symbol]["quantity"])
            demand = new_sells.get(symbol, 0.0) + pending_sell.get(symbol, 0.0)
            if owned < 0 or not math.isfinite(demand) or demand > owned + 1e-8:
                reasons.append("sellable_quantity_exceeded")
        except (KeyError, ValueError, TypeError, OverflowError):
            reasons.append("sellable_quantity_exceeded")
    if plan.get("blocked"):
        reasons.append("some_targets_unplanned")
    if isinstance(out.get("order_plan"), dict):
        out["order_plan"]["broker_execution_allowed"] = False
        out["order_plan"]["new_risk_authorized"] = False
        out["order_plan"]["order_submission_authorized"] = False
    out["execution_gate"] = {
        "execution_mode": "PAPER_TRADING",
        "paper_plan_valid": not reasons,
        "broker_execution_allowed": False,
        "new_risk_authorized": False,
        "order_submission_authorized": False,
        "reason_codes": sorted(set(reasons)) or ["paper_safety_checks_passed"],
        "reserved_buy_notional": round(spent, 2) if math.isfinite(spent) else 0.0,
        "pending_buy_reserved_notional": (
            None if pending_inventory_invalid else round(pending_buy, 2)
        ),
        "pending_sell_reserved_quantity": (
            None if pending_inventory_invalid else dict(sorted(pending_sell.items()))
        ),
        "available_uncommitted_cash": round(remaining_cash, 2),
        "original_broker_reservations_attested": False,
    }
    return out
