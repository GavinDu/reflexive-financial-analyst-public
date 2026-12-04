"""Turn a constrained proposal into an explicit act/no-act decision."""
from __future__ import annotations

from copy import deepcopy


def apply(doc: dict) -> dict:
    out = deepcopy(doc)
    proposal = doc.get("proposal") or {}
    policy = doc.get("policy") or {}
    allocation = policy.get("allocation", policy)
    gate_policy = policy.get("gate", {})
    reasons = []
    act = True
    if proposal.get("status") != "candidate":
        act = False
        reasons.append(proposal.get("reason_code", "proposal_not_candidate"))
    budget = allocation.get("es_budget")
    if budget is None:
        act = False
        reasons.append("missing_es_budget")
    elif proposal.get("cvar") is not None and float(proposal["cvar"]) > float(budget) + 1e-9:
        act = False
        reasons.append("es_budget_exceeded")
    turnover_cap = gate_policy.get("turnover_cap", allocation.get("turnover_cap"))
    if turnover_cap is not None and proposal.get("turnover") is not None and float(proposal["turnover"]) > float(turnover_cap) + 1e-9:
        act = False
        reasons.append("turnover_cap_exceeded")
    band = float(gate_policy.get("no_trade_band", allocation.get("no_trade_band", 0.0)) or 0.0)
    if act and band > 0 and proposal.get("weights") and proposal.get("assets"):
        prior = (doc.get("strategic") or {}).get("prior_weights", {})
        if all(abs(float(w) - float(prior.get(a, 0.0))) <= band
               for a, w in zip(proposal["assets"], proposal["weights"])):
            act = False
            reasons.append("inside_no_trade_band")
    impact = (doc.get("tax") or {}).get("proposal_impact") or {}
    tax_info = None
    if impact.get("status") == "ready":
        ratio_min = float(gate_policy.get("min_benefit_to_cost", 2.0))
        cost_total = float(impact.get("total_cost") or 0.0)
        benefit = float(impact.get("expected_benefit") or 0.0)
        tax_info = {"total_cost": cost_total, "expected_benefit": benefit,
                    "benefit_to_cost": impact.get("benefit_to_cost"),
                    "risk_driven": bool(impact.get("risk_driven")), "min_benefit_to_cost": ratio_min,
                    "flags": impact.get("flags", [])}
        # a trade that costs real money must clear a multiple of that cost,
        # unless it is needed to bring CVaR back inside the budget
        if (act and cost_total > 1e-9 and not impact.get("risk_driven")
                and benefit < ratio_min * cost_total):
            act = False
            reasons.append("edge_below_cost_after_tax")
        if "wash_sale_loss_disallowed" in tax_info["flags"]:
            reasons.append("info_wash_sale_loss_disallowed")
        if "tax_basis_unknown_worst_case" in tax_info["flags"]:
            reasons.append("info_tax_basis_unknown_worst_case")
    if act and not any(not r.startswith("info_") for r in reasons):
        reasons.insert(0, "all_gate_checks_passed")
    out["gate"] = {"act": act, "reason_codes": reasons,
                    "es_budget": budget,
                    "cvar": proposal.get("cvar"),
                    "turnover": proposal.get("turnover"),
                    "no_trade_band": band, "tax": tax_info}
    return out
