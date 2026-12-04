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
    if act and not reasons:
        reasons.append("all_gate_checks_passed")
    out["gate"] = {"act": act, "reason_codes": reasons,
                    "es_budget": budget,
                    "cvar": proposal.get("cvar"),
                    "turnover": proposal.get("turnover"),
                    "no_trade_band": band}
    return out
