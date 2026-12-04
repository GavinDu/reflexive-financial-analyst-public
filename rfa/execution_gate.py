"""Independent order-level fail-closed risk checks for proposed paper ladders."""
from __future__ import annotations

from copy import deepcopy
import math

from rfa.gate import apply as recompute_advisory_gate
from rfa.orders import apply as independently_generate_plan


def apply(doc: dict) -> dict:
    out = deepcopy(doc)
    plan = doc.get("order_plan") or {}
    orders = plan.get("orders") or []
    reasons = []
    if plan.get("mode") != "paper_only" or plan.get("status") != "candidate_paper_only":
        reasons.append("order_plan_not_ready")
    # Paper-plan syntax is NOT an order authorization. Recompute the actual
    # final target rather than trusting gate.act or any supplied pass flag.
    fresh_gate = recompute_advisory_gate(doc)["gate"]
    out["gate"] = fresh_gate
    out["broker_execution_allowed"] = False
    out["new_risk_authorized"] = False
    if not fresh_gate["research_risk_screen_passed"]:
        reasons.append("independent_final_target_gate_did_not_pass")
    if not orders:
        reasons.append("no_order_candidates")
    # A well-funded order can still trade a symbol/side not in the final
    # target. Regenerate the only recognized paper plan from the current
    # point-in-time inputs; reject any changed quantity, quote or intent.
    try:
        canonical = independently_generate_plan(doc)["order_plan"]
        if plan != canonical:
            reasons.append("order_intents_not_canonical")
    except (ValueError, TypeError, KeyError, OverflowError, ZeroDivisionError):
        reasons.append("paper_plan_recomputation_failed")
    book = doc.get("book") or {}
    positions = {p.get("ticker"): p for p in book.get("positions", [])}
    total = float(book.get("total_market_value") or 0)
    floor = float(((doc.get("policy") or {}).get("constraints") or {}).get("cash_floor", 0))
    cash = float((positions.get("CASH") or {}).get("market_value") or 0) - total * floor
    if not math.isfinite(cash) or cash < 0 or not math.isfinite(total) or total <= 0:
        reasons.append("invalid_or_negative_uncommitted_cash")
        cash = 0.0
    spent = 0.0
    sells: dict[str, float] = {}
    ids: set[str] = set()
    for o in orders:
        try:
            sym, side = o["symbol"], o["side"]
            qty, px = float(o["quantity"]), float(o["limit_price"])
            if o["order_id"] in ids:
                reasons.append("duplicate_order_id")
            ids.add(o["order_id"])
            if side not in ("BUY", "SELL") or not math.isfinite(qty * px) or qty <= 0 or px <= 0:
                reasons.append("invalid_order")
                continue
            if side == "BUY":
                spent += qty * px
            else:
                sells[sym] = sells.get(sym, 0) + qty
            if o.get("estimated_fill_probability") is not None:
                reasons.append("unvalidated_fill_probability")
        except (KeyError, ValueError, TypeError):
            reasons.append("malformed_order")
    if spent > cash + 0.011:
        reasons.append("cash_reservation_exceeded")
    for sym, qty in sells.items():
        available = (positions.get(sym) or {}).get("quantity")
        if available is None or qty > float(available) + 1e-8:
            reasons.append("sellable_quantity_exceeded")
    if plan.get("blocked"):
        # Partial plan can be viewed but may not be approved as a complete rebalance.
        reasons.append("some_targets_unplanned")
    if isinstance(out.get("order_plan"), dict):
        out["order_plan"]["broker_execution_allowed"] = False
        out["order_plan"]["new_risk_authorized"] = False
        out["order_plan"]["order_submission_authorized"] = False
    out["execution_gate"] = {
        "paper_plan_valid": not reasons, "broker_execution_allowed": False,
        "new_risk_authorized": False, "order_submission_authorized": False,
        "reason_codes": sorted(set(reasons)) or ["paper_safety_checks_passed"],
        "reserved_buy_notional": round(spent, 2), "available_uncommitted_cash": round(cash, 2),
    }
    return out
