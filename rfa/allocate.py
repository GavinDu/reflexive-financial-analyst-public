"""Document adapter for the existing research CVaR allocator."""
from __future__ import annotations

import numpy as np

from reflexive.research.allocator import cvar_allocate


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
    positions = {p.get("ticker"): p for p in book.get("positions", [])}
    w_prev = np.array([float((positions.get(a) or {}).get("weight") or 0.0)
                       for a in assets])
    if w_prev.sum() <= 0:
        w_prev[-1] = 1.0
    else:
        w_prev = w_prev / w_prev.sum()
    p = policy.get("allocation", policy)
    mu = np.array(strategic.get("mu") or p.get("mu") or [0.0] * len(assets), dtype=float)
    cost = np.array(p.get("cost") or [0.0] * len(assets), dtype=float)
    w_max = np.array(p.get("w_max") or [1.0] * len(assets), dtype=float)
    es_budget = p.get("es_budget")
    if es_budget is None:
        out["proposal"] = {"status": "not_ready", "reason_code": "missing_es_budget"}
        return out
    cost_sell = None
    tax = doc.get("tax") or {}
    vec = tax.get("cost_vectors") or {}
    if tax.get("status") == "ready" and vec.get("assets") == list(assets):
        # tax layer supplies all-in per-asset costs: buy = transaction cost,
        # sell = transaction cost + tax triggered by the sale
        cost = np.maximum(cost, np.array(vec["cost_buy"], dtype=float))
        cost_sell = np.maximum(np.array(vec["cost_sell"], dtype=float), cost)
    result = cvar_allocate(np.asarray(returns, dtype=float), mu, w_prev, cost,
                           float(es_budget), w_max,
                           alpha=float(p.get("alpha", 0.95)),
                           turnover_cap=p.get("turnover_cap"), cost_sell=cost_sell)
    if result is None:
        proposal = {"status": "infeasible", "reason_code": "allocation_lp_failed"}
    else:
        proposal = {"status": "candidate", "assets": list(assets),
                    "weights": result["w"].tolist(),
                    "turnover": result["turnover"], "cvar": result["cvar"],
                    "net_expected_return": result["net_exp_ret"],
                    "trade_cost_model": "tax_aware_asymmetric" if cost_sell is not None else "symmetric"}
    out["proposal"] = proposal
    return out
