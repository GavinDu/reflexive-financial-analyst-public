"""Fail-closed allocation decision, independently verifying final portfolio risk."""
from __future__ import annotations

from copy import deepcopy

import numpy as np

from reflexive.research.risk import scenario_cvar_loss
from rfa.constrain import apply as validate_constraints
from rfa.portfolio_contract import validated_prior_weights


def _verify(doc: dict, proposal: dict) -> tuple[dict, list[str]]:
    """Check the final weights against the actual scenario matrix and book.

    No optimization or repair is permitted here. This defends against stale
    CVaR/turnover fields and downstream modification of optimized weights.
    """
    reasons: list[str] = []
    verified: dict = {}
    assets = proposal.get("assets")
    weights = proposal.get("weights")
    if not isinstance(assets, list) or not assets or not isinstance(weights, list):
        return verified, ["missing_allocated_weights"]
    # A mutable JSON status field is not independent proof. Re-run the
    # deterministic policy checker on the exact final weights even if the
    # upstream caller forged constraint_status="passed".
    constraints = validate_constraints(doc).get("proposal") or {}
    if (constraints.get("status") != "candidate"
            or constraints.get("constraint_status") != "passed"):
        reasons.append("hard_constraints_rejected_on_recheck")
    scenario = doc.get("scenarios") or {}
    if scenario.get("source") == "policy_stress_only":
        reasons.append("missing_historical_returns")
    try:
        w = np.asarray(weights, dtype=float)
        r = np.asarray(scenario.get("returns"), dtype=float)
        alpha = float(((doc.get("policy") or {}).get("allocation") or {}).get("alpha", 0.95))
        if (len(set(assets)) != len(assets) or w.shape != (len(assets),)
                or r.ndim != 2 or r.shape[1] != len(assets)
                or r.shape[0] == 0 or scenario.get("assets") != assets
                or not np.isfinite(w).all() or not np.isfinite(r).all()
                or not 0 < alpha < 1 or abs(w.sum() - 1) > 1e-6):
            raise ValueError("invalid weights or scenarios")
        # A nonempty matrix alone is not evidence of observed historical
        # returns. All declared historical and policy-stress rows must be
        # counted, and the count fields must not be coerced bool/string/float.
        # This is consistency checking only: provider source truth still
        # requires original, independently attested market receipts.
        n_hist = scenario.get("historical_count")
        n_stress = scenario.get("stress_count", 0)
        if (type(n_hist) is not int or n_hist < 1
                or type(n_stress) is not int or n_stress < 0
                or n_hist + n_stress != r.shape[0]):
            reasons.append("inconsistent_historical_scenario_coverage")
        # The CLI consumes canonical risk calculations instead of maintaining
        # a divergent second CVaR implementation.
        cvar = scenario_cvar_loss(r, w, alpha=alpha)
        verified["cvar"] = cvar
        reported = proposal.get("cvar")
        if reported is None or not np.isfinite(float(reported)) or cvar > float(reported) + 1e-5:
            reasons.append("stale_or_understated_cvar")
        prev = np.asarray(validated_prior_weights(
            doc.get("book") or {}, assets), dtype=float)
        turnover = float(np.abs(w - prev).sum())
        if not np.isfinite(turnover):
            raise ValueError("nonfinite reconstructed turnover")
        verified["turnover"] = turnover
        reported_turnover = proposal.get("turnover")
        if (reported_turnover is None
                or not np.isfinite(float(reported_turnover))
                or float(reported_turnover) < 0
                or turnover > float(reported_turnover) + 1e-5):
            reasons.append("stale_or_understated_turnover")
    except (ValueError, TypeError, OverflowError):
        reasons.append("invalid_or_missing_risk_scenarios")
    return verified, reasons


def apply(doc: dict) -> dict:
    out = deepcopy(doc)
    proposal = doc.get("proposal") or {}
    policy = doc.get("policy") or {}
    allocation = policy.get("allocation", policy)
    gate_policy = policy.get("gate", {})
    reasons: list[str] = []
    if proposal.get("status") != "candidate":
        reasons.append(proposal.get("reason_code", "proposal_not_candidate"))
    # Hypothesis/research probabilities are not validated risk-on alpha.
    # The human-approved research registry and an independently verified
    # empirical forecasting contract must be integrated before promotion.
    # A caller-controlled calibration_eligible=True flag is insufficient.
    unapproved_sources = {"llm", "bayes", "news", "hidden", "research_alpha"}
    if (proposal.get("signal_source") in unapproved_sources
            or proposal.get("research_alpha") is True):
        reasons.append("unapproved_research_alpha")

    verified, verification_reasons = _verify(doc, proposal)
    reasons.extend(verification_reasons)

    budget = allocation.get("es_budget")
    if budget is None:
        reasons.append("missing_es_budget")
    else:
        try:
            if not np.isfinite(float(budget)) or float(budget) < 0:
                reasons.append("invalid_es_budget")
            elif verified.get("cvar") is not None and verified["cvar"] > float(budget) + 1e-9:
                reasons.append("es_budget_exceeded")
        except (ValueError, TypeError):
            reasons.append("invalid_es_budget")
    turnover_cap = gate_policy.get("turnover_cap", allocation.get("turnover_cap"))
    if turnover_cap is not None:
        try:
            cap = float(turnover_cap)
            if not np.isfinite(cap) or not 0 <= cap <= 2:
                reasons.append("invalid_turnover_cap")
            elif verified.get("turnover") is not None and (
                    verified["turnover"] > cap + 1e-9):
                reasons.append("turnover_cap_exceeded")
        except (ValueError, TypeError, OverflowError):
            reasons.append("invalid_turnover_cap")
    try:
        raw_band = gate_policy.get(
            "no_trade_band", allocation.get("no_trade_band", 0.0))
        band = float(raw_band if raw_band is not None else 0.0)
        if not np.isfinite(band) or not 0 <= band <= 1:
            raise ValueError("invalid band")
    except (ValueError, TypeError, OverflowError):
        band = None
        reasons.append("invalid_no_trade_band")
    if band is not None and band > 0 and proposal.get("weights") and proposal.get("assets"):
        prior = (doc.get("strategic") or {}).get("prior_weights", {})
        if all(abs(float(w) - float(prior.get(a, 0.0))) <= band
               for a, w in zip(proposal["assets"], proposal["weights"])):
            reasons.append("inside_no_trade_band")

    tax_eval = (doc.get("tax_costs") or {}).get("evaluation") or {}
    if tax_eval:
        if tax_eval.get("blocked_sales"):
            reasons.append("tax_lot_data_missing_for_sale")
        else:
            all_in_cost = float(tax_eval.get("estimated_all_in_cost") or 0.0)
            benefit = proposal.get("expected_benefit", proposal.get("net_expected_return"))
            exempt = bool(tax_eval.get("risk_budget_exempt"))
            total_value = float((doc.get("book") or {}).get("total_market_value") or 0.0)
            benefit_value = None if benefit is None else float(benefit) * total_value
            if benefit_value is not None and all_in_cost > 0 and not exempt and benefit_value < 2.0 * all_in_cost:
                reasons.append("benefit_less_than_2x_all_in_cost")
            if exempt and all_in_cost > 0:
                reasons.append("risk_budget_repair_cost_exempt")

    act = not any(r != "risk_budget_repair_cost_exempt" for r in reasons)
    if act and not reasons:
        reasons.append("all_gate_checks_passed")
    out["gate"] = {
        "act": act,
        "reason_codes": sorted(set(reasons)),
        "es_budget": budget,
        "cvar": verified.get("cvar"),
        "turnover": verified.get("turnover"),
        "no_trade_band": band,
        "risk_recomputed_from_final_weights": "cvar" in verified,
    }
    return out
