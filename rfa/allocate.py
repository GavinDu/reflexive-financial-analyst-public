"""Document adapter for the existing research CVaR allocator."""
from __future__ import annotations

import numpy as np

from reflexive.research.allocator import cvar_allocate
from rfa.portfolio_contract import validated_prior_weights


def apply(doc: dict) -> dict:
    out = dict(doc)
    book = doc.get("book") or {}
    policy = doc.get("policy") or {}
    strategic = doc.get("strategic") or {}
    scenarios = doc.get("scenarios") or {}
    assets = strategic.get("assets") or scenarios.get("assets")
    returns = scenarios.get("returns")
    if not assets or returns is None:
        out["proposal"] = {"status": "not_ready", "reason_code": "missing_scenarios"}
        return out
    if (not isinstance(assets, list) or
            scenarios.get("assets") != assets):
        out["proposal"] = {
            "status": "not_ready",
            "reason_code": "scenario_asset_order_mismatch",
        }
        return out
    try:
        w_prev = np.asarray(validated_prior_weights(book, assets), dtype=float)
    except (ValueError, TypeError):
        out["proposal"] = {
            "status": "not_ready",
            "reason_code": "incomplete_or_unreconciled_prior_book",
        }
        return out
    p = policy.get("allocation", policy)
    mu = np.array(strategic.get("mu") or p.get("mu") or [0.0] * len(assets), dtype=float)
    cost = np.array(p.get("cost") or [0.0] * len(assets), dtype=float)
    w_max = np.array(p.get("w_max") or [1.0] * len(assets), dtype=float)
    hard = policy.get("constraints") or {}
    floors, caps = hard.get("min_weights") or {}, hard.get("max_weights") or {}
    try:
        positive_unmodeled_floor = any(
            float(floor or 0.0) > 0 for symbol, floor in floors.items()
            if symbol not in assets)
        missing_cash_floor = ("CASH" not in assets
                              and float(hard.get("cash_floor", 0.0) or 0.0) > 0)
    except (ValueError, TypeError, OverflowError):
        out["proposal"] = {
            "status": "not_ready", "reason_code": "invalid_hard_weight_policy"}
        return out
    if positive_unmodeled_floor or missing_cash_floor:
        out["proposal"] = {
            "status": "infeasible", "reason_code": "required_asset_missing_from_universe"}
        return out
    w_min = np.array([max(float(floors.get(a, 0.0) or 0.0),
                          float(hard.get("cash_floor", 0.0) or 0.0)
                          if a == "CASH" else 0.0) for a in assets])
    w_max = np.minimum(w_max, [float(caps.get(a, 1.0))
                                for a in assets])
    # Previously rfa-constrain changed LP weights without re-solving CVaR;
    # express all hard bounds inside the optimizer instead.
    for i, a in enumerate(assets):
        if a in set(hard.get("unsellable_tickers") or []):
            w_min[i] = max(w_min[i], w_prev[i])
            w_max[i] = min(w_max[i], w_prev[i])
    if (w_min > w_max + 1e-10).any() or w_min.sum() > 1 + 1e-10 or w_max.sum() < 1 - 1e-10:
        out["proposal"] = {"status": "infeasible", "reason_code": "hard_weight_bounds_infeasible"}
        return out
    tax = doc.get("tax_costs") or {}
    rates = tax.get("asset_rates") or {}
    sell_blocked = set(tax.get("sell_blocked_tickers") or [])
    sell_cost = np.array([float(rates.get(str(a).upper(), rates.get("default", 0.0)))
                          for a in assets], dtype=float)
    sell_allowed = np.array([str(a).upper() not in sell_blocked for a in assets], dtype=bool)
    es_budget = p.get("es_budget")
    if es_budget is None:
        out["proposal"] = {"status": "not_ready", "reason_code": "missing_es_budget"}
        return out
    result = cvar_allocate(np.asarray(returns, dtype=float), mu, w_prev, cost,
                           float(es_budget), w_max,
                           alpha=float(p.get("alpha", 0.95)),
                           turnover_cap=p.get("turnover_cap"),
                           sell_cost=sell_cost,
                           sell_allowed=sell_allowed, w_min=w_min)
    if result is None:
        proposal = {"status": "infeasible", "reason_code": "allocation_lp_failed"}
    else:
        proposal = {"status": "candidate", "assets": list(assets),
                    "weights": result["w"].tolist(),
                    "turnover": result["turnover"], "cvar": result["cvar"],
                    "expected_return": result["expected_return"],
                    "trading_cost": result["trading_cost"],
                    "tax_cost": result["tax_cost"],
                    "net_expected_return": result["net_exp_ret"]}
    out["proposal"] = proposal
    return out
