"""Offline RFA paper-fill research; NEVER commits orders, positions or cash."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import json

from reflexive.research.paper_fills import (
    FillAssumptions, simulate_limit_fill,
)


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict:
    """Reject last-key-wins JSON silently replacing an execution quote."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate paper execution bar JSON key")
        result[key] = value
    return result


def apply(doc: dict, *, bars: str | Path,
          evaluated_at: str, assumptions: dict | None = None) -> dict:
    if not isinstance(doc, dict) or doc.get("schema") != "rfa/1":
        raise ValueError("paper simulation requires an rfa/1 document")
    events = json.loads(Path(bars).read_text(),
                        object_pairs_hook=_unique_json_object)
    if (not isinstance(events, dict)
            or any(not isinstance(key, str) or not key.strip()
                   or not isinstance(value, dict)
                   for key, value in events.items())):
        raise ValueError("bars JSON must map order_id to one execution bar")
    if assumptions is not None and not isinstance(assumptions, dict):
        raise ValueError("paper fill assumptions must be a mapping")
    policy = FillAssumptions(**(assumptions if assumptions is not None else {}))
    # Explicit None/False/0/{} order lists must not silently mean
    # that all outstanding candidate orders or execution bars disappeared.
    plan = doc.get("order_plan", {})
    if not isinstance(plan, dict):
        raise ValueError("malformed paper simulation order plan")
    orders = plan.get("orders", [])
    if not isinstance(orders, list) or any(
            not isinstance(order, dict) for order in orders):
        raise ValueError("malformed paper simulation order list")
    identities = [order.get("order_id") for order in orders]
    if (any(not isinstance(identity, str) or not identity.strip()
            for identity in identities)
            or len(set(identities)) != len(identities)):
        raise ValueError("duplicate or invalid simulated paper order IDs")
    if orders and plan.get("mode") != "paper_only":
        raise ValueError("paper simulation refuses non-paper orders")
    if set(events) - set(identities):
        raise ValueError("execution bars contain unmatched paper order IDs")
    result = []
    if plan.get("mode") == "paper_only":
        for order in orders:
            ident = order["order_id"]
            quote = events.get(ident, {})
            enriched = dict(order)
            enriched["submitted_at"] = order.get("plan_asof", doc.get("asof"))
            fill = simulate_limit_fill(enriched, quote,
                                       assumptions=policy,
                                       evaluated_at=evaluated_at)
            result.append({"order_id": ident, "symbol": order.get("symbol"),
                           **fill})
    out = deepcopy(doc)
    out["paper_simulation"] = {
        "status": "research_only", "engine": "bar_impact_limit_paper_approximation",
        "fills": result, "n_fills": sum(
            1 for row in result if row["filled_quantity"] > 0),
        "assumptions": policy.__dict__, "source": str(bars),
        "promotion_authorized": False, "broker_execution_allowed": False,
        "limitations": [
            "No L2/L3 queue position, actual cancellation race or settlement.",
            "Bar volume and volatility are only known after bar close.",
            "A simulated marketable fill is NOT an observed broker fill.",
            "This is not a trusted order/position/cash ledger.",
        ],
    }
    return out
