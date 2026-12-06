"""Apply hard portfolio constraints after allocation and before gating."""

from __future__ import annotations

from copy import deepcopy


def apply(doc: dict) -> dict:
    out = deepcopy(doc)
    proposal = deepcopy(doc.get("proposal") or {})
    policy = doc.get("policy") or {}
    constraints = policy.get("constraints", {})
    assets = proposal.get("assets") or []
    weights = proposal.get("weights")
    if proposal.get("status") != "candidate" or not assets or weights is None:
        out["proposal"] = proposal
        return out
    if len(assets) != len(weights):
        proposal.update(
            {"status": "infeasible", "reason_code": "asset_weight_length_mismatch"}
        )
        out["proposal"] = proposal
        return out
    book = {p.get("ticker"): p for p in (doc.get("book") or {}).get("positions", [])}
    floors = constraints.get("min_weights", {})
    caps = constraints.get("max_weights", {})
    fixed = set(constraints.get("unsellable_tickers", []) or [])
    cash_floor = float(constraints.get("cash_floor", 0.0) or 0.0)
    result = [max(0.0, float(w)) for w in weights]
    fixed_sum = 0.0
    for i, asset in enumerate(assets):
        current = float((book.get(asset) or {}).get("weight") or 0.0)
        if asset in fixed:
            result[i] = current
            fixed_sum += current
        result[i] = max(result[i], float(floors.get(asset, 0.0) or 0.0))
        cap = caps.get(asset)
        if cap is not None:
            result[i] = min(result[i], float(cap))
    if fixed_sum > 1.0 + 1e-9:
        proposal.update(
            {"status": "infeasible", "reason_code": "fixed_weights_exceed_one"}
        )
        out["proposal"] = proposal
        return out
    cash_idx = next((i for i, a in enumerate(assets) if a == "CASH"), None)
    if cash_idx is not None:
        result[cash_idx] = max(result[cash_idx], cash_floor)
    total = sum(result)
    movable = [i for i, a in enumerate(assets) if a not in fixed]
    if total > 1.0 + 1e-9:
        excess = total - 1.0
        for i in sorted(movable, key=lambda j: result[j], reverse=True):
            floor = float(floors.get(assets[i], 0.0) or 0.0)
            cut = min(excess, max(0.0, result[i] - floor))
            result[i] -= cut
            excess -= cut
            if excess <= 1e-10:
                break
        if excess > 1e-8:
            proposal.update(
                {"status": "infeasible", "reason_code": "floors_exceed_one"}
            )
            out["proposal"] = proposal
            return out
    elif total < 1.0 - 1e-9:
        room = 1.0 - total
        for i in sorted(movable, key=lambda j: result[j]):
            cap = float(caps.get(assets[i], 1.0))
            add = min(room, max(0.0, cap - result[i]))
            result[i] += add
            room -= add
            if room <= 1e-10:
                break
        if room > 1e-8:
            proposal.update({"status": "infeasible", "reason_code": "caps_below_one"})
            out["proposal"] = proposal
            return out
    proposal["weights"] = result
    proposal["constraint_status"] = "passed"
    proposal["reason_codes"] = ["hard_constraints_applied"]
    out["proposal"] = proposal
    return out
