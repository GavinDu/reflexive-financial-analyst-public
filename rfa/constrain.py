"""Independent, non-mutating validation of hard portfolio constraints.

The CVaR solver must receive the policy bounds before optimization. Changing
weights after the LP has solved makes the stored CVaR, costs and turnover stale.
This stage therefore verifies or fails closed; it never "repairs" weights.
"""
from __future__ import annotations

import math
from copy import deepcopy


def apply(doc: dict) -> dict:
    out = deepcopy(doc)
    proposal = deepcopy(doc.get("proposal") or {})
    if proposal.get("status") != "candidate":
        out["proposal"] = proposal
        return out

    assets = proposal.get("assets") or []
    weights = proposal.get("weights")
    reasons: list[str] = []
    if not assets or not isinstance(weights, list) or len(assets) != len(weights):
        reasons.append("asset_weight_length_mismatch")
    elif len(set(assets)) != len(assets):
        reasons.append("duplicate_assets")
    else:
        try:
            w = [float(x) for x in weights]
            if any(not math.isfinite(x) or x < -1e-9 or x > 1 + 1e-9 for x in w):
                reasons.append("invalid_weights")
            if abs(sum(w) - 1.0) > 1e-6:
                reasons.append("weights_do_not_sum_to_one")
            policy = doc.get("policy") or {}
            limits = policy.get("constraints") or {}
            floors, caps = limits.get("min_weights") or {}, limits.get("max_weights") or {}
            # An omitted CASH sleeve has weight zero in a fully invested
            # target; no positive cash floor may vanish by omission.
            # The same rule applies to any configured positive hard floor.
            if any(float(floor or 0.0) > 0 for symbol, floor in floors.items()
                   if symbol not in assets):
                reasons.append("omitted_hard_floor_asset")
            if "CASH" not in assets and float(limits.get("cash_floor", 0.0) or 0.0) > 0:
                reasons.append("omitted_cash_floor_asset")
            allocation = policy.get("allocation", policy)
            lp_caps = allocation.get("w_max")
            current = {p.get("ticker"): float(p.get("weight") or 0.0)
                       for p in (doc.get("book") or {}).get("positions", [])}
            fixed = set(limits.get("unsellable_tickers") or [])
            for i, (asset, weight) in enumerate(zip(assets, w)):
                floor = max(float(floors.get(asset, 0.0) or 0.0),
                            float(limits.get("cash_floor", 0.0) or 0.0)
                            if asset == "CASH" else 0.0)
                cap = min(float(caps.get(asset, 1.0)), 
                          float(lp_caps[i]) if lp_caps is not None else 1.0)
                if weight < floor - 1e-7 or weight > cap + 1e-7:
                    reasons.append("hard_weight_limit_breached")
                if asset in fixed and abs(weight - current.get(asset, 0.0)) > 1e-7:
                    reasons.append("fixed_position_modified")
        except (ValueError, TypeError, KeyError, IndexError, OverflowError):
            reasons.append("invalid_constraint_inputs")

    if reasons:
        proposal.update({
            "status": "infeasible",
            "constraint_status": "blocked",
            "reason_code": reasons[0],
            "reason_codes": sorted(set(reasons)),
        })
    else:
        proposal["constraint_status"] = "passed"
        proposal["reason_codes"] = ["hard_constraints_verified"]
    out["proposal"] = proposal
    return out
