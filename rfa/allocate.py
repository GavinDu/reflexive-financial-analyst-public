"""Document adapter for the existing research CVaR allocator."""
from __future__ import annotations

import math

import numpy as np

from reflexive.research.allocator import cvar_allocate


def apply(doc: dict) -> dict:
    out = dict(doc)
    book = doc.get("book") or {}
    policy = doc.get("policy") or {}
    strategic = doc.get("strategic") or {}
    if type(strategic) is not dict:
        out["proposal"] = {"status": "not_ready", "reason_code": "invalid_asset_inventory"}
        return out
    scenarios = doc.get("scenarios")
    if scenarios is None:
        out["proposal"] = {"status": "not_ready", "reason_code": "missing_scenarios"}
        return out
    if type(scenarios) is not dict:
        out["proposal"] = {"status": "not_ready", "reason_code": "invalid_scenario_returns"}
        return out
    selected = strategic.get("assets")
    assets = (scenarios.get("assets") if selected is None
              or (type(selected) is list and not selected) else selected)
    returns = scenarios.get("returns")
    if assets is None or (type(assets) is list and not assets) or returns is None:
        out["proposal"] = {"status": "not_ready", "reason_code": "missing_scenarios"}
        return out
    if (type(assets) is not list or not 1 <= len(assets) <= 1000
            or any(type(a) is not str or not a or a != a.strip()
                   for a in assets) or len(set(assets)) != len(assets)):
        out["proposal"] = {"status": "not_ready", "reason_code": "invalid_asset_inventory"}
        return out
    # An LP scenario matrix without exact column identities may silently
    # attribute one instrument's loss to another. Never infer column order.
    panel_assets = scenarios.get("assets")
    if (type(panel_assets) is not list
            or any(type(a) is not str for a in panel_assets)
            or panel_assets != assets):
        out["proposal"] = {"status": "not_ready", "reason_code": "scenario_asset_mismatch"}
        return out
    # Reject coercive JSON numbers, ragged panels and unbounded histories
    # before allocating a NumPy array or invoking the HiGHS solver.
    if (type(returns) is not list or not 1 <= len(returns) <= 10000
            or len(returns) * len(assets) > 250000):
        out["proposal"] = {"status": "not_ready", "reason_code": "invalid_scenario_returns"}
        return out
    scenario_rows = []
    try:
        for row in returns:
            if type(row) is not list or len(row) != len(assets):
                raise ValueError("ragged scenario observation")
            if any(type(value) not in (int, float) for value in row):
                raise ValueError("coercive scenario observation")
            values = [float(value) for value in row]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("nonfinite scenario observation")
            scenario_rows.append(values)
    except (ValueError, OverflowError, TypeError):
        out["proposal"] = {"status": "not_ready", "reason_code": "invalid_scenario_returns"}
        return out
    scenario_matrix = np.asarray(scenario_rows, dtype=float)
    # Never infer 100% of the LAST asset when the source book is missing.
    # This could silently invent ownership of a risky security instead of
    # the expected base CASH balance and contaminate the CVaR LP.
    if not isinstance(book, dict) or not isinstance(book.get("positions"), list):
        out["proposal"] = {"status": "not_ready", "reason_code": "missing_or_invalid_book"}
        return out
    rows = book["positions"]
    if (len(rows) != len(assets)
            or any(not isinstance(row, dict) or type(row.get("ticker")) is not str
                   for row in rows)):
        out["proposal"] = {"status": "not_ready", "reason_code": "book_asset_mismatch"}
        return out
    positions = {row["ticker"]: row for row in rows}
    if len(positions) != len(rows) or set(positions) != set(assets):
        out["proposal"] = {"status": "not_ready", "reason_code": "book_asset_mismatch"}
        return out
    raw_weights = [positions[a].get("weight") for a in assets]
    if any(type(w) not in (int, float) for w in raw_weights):
        out["proposal"] = {"status": "not_ready", "reason_code": "unfunded_or_coerced_book"}
        return out
    try:
        weights = [float(w) for w in raw_weights]
    except (OverflowError, TypeError, ValueError):
        out["proposal"] = {"status": "not_ready", "reason_code": "unfunded_or_coerced_book"}
        return out
    if (any(not math.isfinite(w) or not 0 <= w <= 1 for w in weights)
            or abs(math.fsum(weights) - 1.0) > 1e-8):
        out["proposal"] = {"status": "not_ready", "reason_code": "unfunded_or_coerced_book"}
        return out
    w_prev = np.asarray(weights, dtype=float)
    p = policy.get("allocation", policy)
    mu = np.array(strategic.get("mu") or p.get("mu") or [0.0] * len(assets), dtype=float)
    cost = np.array(p.get("cost") or [0.0] * len(assets), dtype=float)
    w_max = np.array(p.get("w_max") or [1.0] * len(assets), dtype=float)
    tax = doc.get("tax_costs") or {}
    rates = tax.get("asset_rates") or {}
    sell_blocked = set(tax.get("sell_blocked_tickers") or [])
    # CASH is the base-currency funding balance, not a taxable sale.
    # This must match rfa.tax.evaluate's accounting: otherwise the CVaR
    # optimizer can wrongly suppress purchases by taxing spent USD cash.
    if any(str(a).upper() == "CASH" for a in assets):
        if "CASH" in sell_blocked:
            out["proposal"] = {"status": "not_ready", "reason_code": "invalid_cash_lot_block"}
            return out
        if "CASH" in rates:
            raw_cash_rate = rates["CASH"]
            if (type(raw_cash_rate) not in (int, float)
                    or not math.isfinite(raw_cash_rate) or raw_cash_rate != 0):
                out["proposal"] = {"status": "not_ready", "reason_code": "invalid_cash_tax_rate"}
                return out
    sell_cost = np.array([0.0 if str(a).upper() == "CASH"
                          else float(rates.get(str(a).upper(), rates.get("default", 0.0)))
                          for a in assets], dtype=float)
    sell_allowed = np.array([str(a).upper() not in sell_blocked for a in assets], dtype=bool)
    es_budget = p.get("es_budget")
    if es_budget is None:
        out["proposal"] = {"status": "not_ready", "reason_code": "missing_es_budget"}
        return out
    result = cvar_allocate(scenario_matrix, mu, w_prev, cost,
                           float(es_budget), w_max,
                           alpha=float(p.get("alpha", 0.95)),
                           turnover_cap=p.get("turnover_cap"),
                           sell_cost=sell_cost,
                           sell_allowed=sell_allowed)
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
