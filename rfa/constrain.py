"""Independent, non-mutating check of hard portfolio limits.

rfa-allocate passes these limits to the CVaR LP as bounds. Changing weights
after the LP has solved would leave the stored CVaR, costs and turnover
describing a different portfolio, so this stage verifies the final weights or
fails closed. It never repairs them.
"""

from __future__ import annotations

import math
from copy import deepcopy

from reflexive.research.target_mix import outside_band, target_bounds
from rfa.eligibility import research_only


def _fraction(value: object) -> float:
    """Read a finite JSON number in [0, 1]; never text, bool or huge ints."""
    if type(value) not in (int, float):
        raise ValueError("expected a finite JSON number")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError("expected a fraction between 0 and 1")
    return number


def _reasons(doc: dict, assets: object, weights: object) -> list[str]:
    if (
        type(assets) is not list
        or not assets
        or type(weights) is not list
        or len(assets) != len(weights)
    ):
        return ["asset_weight_length_mismatch"]
    if any(type(a) is not str for a in assets) or len(set(assets)) != len(assets):
        return ["duplicate_assets"]
    reasons: list[str] = []
    try:
        w = []
        for x in weights:
            if type(x) not in (int, float) or not math.isfinite(float(x)):
                raise ValueError("invalid weight")
            w.append(float(x))
        frozen = research_only(doc.get("instruments"), assets, doc.get("asof"))
        if isinstance(frozen, str):
            reasons.append(frozen)
        elif frozen:
            held = {
                p.get("ticker"): p.get("weight")
                for p in ((doc.get("book") or {}).get("positions") or [])
                if isinstance(p, dict)
            }
            for i in frozen:
                now = held.get(assets[i])
                now = 0.0 if now is None else _fraction(now)
                if abs(w[i] - now) > 1e-7:
                    reasons.append("research_only_position_modified")
                    break
        if any(x < -1e-9 or x > 1 + 1e-9 for x in w):
            reasons.append("invalid_weights")
        if abs(math.fsum(w) - 1.0) > 1e-6:
            reasons.append("weights_do_not_sum_to_one")
        policy = doc.get("policy") or {}
        limits = policy.get("constraints") or {}
        floors = limits.get("min_weights") or {}
        caps = limits.get("max_weights") or {}
        fixed = limits.get("unsellable_tickers") or []
        if type(floors) is not dict or type(caps) is not dict or type(fixed) is not list:
            raise ValueError("malformed hard limits")
        raw_cash_floor = limits.get("cash_floor", 0.0)
        cash_floor = 0.0 if raw_cash_floor is None else _fraction(raw_cash_floor)
        # An omitted asset has weight zero in a fully invested target, so no
        # positive floor (including a cash floor) may vanish by omission.
        if any(_fraction(f) > 0 for a, f in floors.items() if a not in assets):
            reasons.append("omitted_hard_floor_asset")
        if "CASH" not in assets and cash_floor > 0:
            reasons.append("omitted_cash_floor_asset")
        allocation = policy.get("allocation", policy)
        lp_caps = allocation.get("w_max") if isinstance(allocation, dict) else None
        if lp_caps is not None and (
            type(lp_caps) is not list or len(lp_caps) != len(assets)
        ):
            raise ValueError("malformed allocator caps")
        if isinstance(allocation, dict) and allocation.get("target_weights") is not None:
            low, high = target_bounds(
                assets, allocation["target_weights"], allocation.get("target_band")
            )
            if outside_band(w, low, high):
                reasons.append("target_band_breached")
        book = doc.get("book") or {}
        current = {
            p.get("ticker"): p.get("weight")
            for p in book.get("positions", [])
            if isinstance(p, dict)
        }
        for i, (asset, weight) in enumerate(zip(assets, w)):
            floor = max(
                _fraction(floors.get(asset, 0.0)),
                cash_floor if asset == "CASH" else 0.0,
            )
            cap = min(
                _fraction(caps.get(asset, 1.0)),
                _fraction(lp_caps[i]) if lp_caps is not None else 1.0,
            )
            if weight < floor - 1e-7 or weight > cap + 1e-7:
                reasons.append("hard_weight_limit_breached")
            if asset in fixed and (
                asset not in current
                or abs(weight - _fraction(current[asset])) > 1e-7
            ):
                reasons.append("fixed_position_modified")
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, AttributeError):
        reasons.append("invalid_constraint_inputs")
    return reasons


def apply(doc: dict) -> dict:
    out = deepcopy(doc)
    proposal = deepcopy(doc.get("proposal") or {})
    if proposal.get("status") != "candidate":
        out["proposal"] = proposal
        return out
    reasons = _reasons(doc, proposal.get("assets"), proposal.get("weights"))
    if reasons:
        proposal.update(
            {
                "status": "infeasible",
                "constraint_status": "blocked",
                "reason_code": reasons[0],
                "reason_codes": sorted(set(reasons)),
            }
        )
    else:
        proposal["constraint_status"] = "passed"
        proposal["reason_codes"] = ["hard_constraints_verified"]
    out["proposal"] = proposal
    return out
