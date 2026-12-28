"""Final-target research decision screen; never an order authorization.

Every caller, including the paper ladder, MUST re-evaluate this function
instead of trusting a serialized `gate.act` field. There is no human release
or independently witnessed market source in an RFA JSON document.
"""

from __future__ import annotations

import math
from copy import deepcopy
from datetime import UTC, datetime

from pydantic import ValidationError

from reflexive.research.final_target_risk import (
    FinalTargetRiskPolicy,
    assess_final_target,
)
from rfa.constrain import apply as verify_constraints
from rfa.gate_cost_presence import candidate_cost_receipt_gap
from rfa.trade_case import improvement, repairs

# Hypothesis or research probabilities are not validated risk-on alpha. A
# caller-set calibration flag is not enough to treat them as approved.
UNAPPROVED_SIGNAL_SOURCES = frozenset({"llm", "bayes", "news", "hidden", "research_alpha"})


def _number(value: object) -> float:
    if type(value) not in (float, int):
        raise ValueError("expected a finite JSON number")
    try:
        result = float(value)
    except (OverflowError, ValueError, TypeError) as exc:
        raise ValueError("invalid number") from exc
    if not math.isfinite(result):
        raise ValueError("non-finite number")
    return result


def _time(value: object) -> datetime:
    if not isinstance(value, str):
        raise TypeError("timestamp must be an offset-aware string")
    if "Z" in value[:-1]:
        raise ValueError("gate timestamp contains embedded Z")
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError("timestamp must have an offset")
    return dt.astimezone(UTC)


def _quotes(raw: object, assets: list[str]) -> dict:
    """Normalize *only* numeric screening quotes, not quote provenance.

    The orders CLI accepts bid/ask/asof; the research API also accepts the
    #41 price/observed_at shape. Reject nonsense instead of guessing prices.
    """
    if not isinstance(raw, dict):
        return {}
    converted = {}
    for asset in assets:
        if asset == "CASH":
            continue
        quote = raw.get(asset)
        if not isinstance(quote, dict):
            continue
        if set(quote) == {"price", "observed_at"}:
            converted[asset] = dict(quote)
            continue
        try:
            bid, ask = _number(quote["bid"]), _number(quote["ask"])
            if not (0 < bid <= ask) or not isinstance(quote["asof"], str):
                raise ValueError("invalid bid/ask/clock")
            converted[asset] = {"price": (bid + ask) / 2, "observed_at": quote["asof"]}
        except (KeyError, ValueError, TypeError, OverflowError):
            converted[asset] = {"price": 0.0, "observed_at": ""}
    return converted


def _book_prior(doc: dict, assets: list[str], cutoff: datetime) -> list[float]:
    book = doc.get("book") or {}
    if not isinstance(book, dict) or not isinstance(book.get("positions"), list):
        raise TypeError("missing book positions")
    if _number(book["total_market_value"]) <= 0:
        raise ValueError("missing/invalid book value")
    at = _time(book["asof"])
    age = (cutoff - at).total_seconds()
    if age < 0 or age > 36 * 3600:
        raise ValueError("stale or future portfolio snapshot")
    positions = book["positions"]
    symbols = [p.get("ticker") for p in positions if isinstance(p, dict)]
    if len(symbols) != len(set(symbols)) or set(symbols) != set(assets):
        raise ValueError("book and proposal asset universe mismatch")
    by_symbol = {p["ticker"]: p for p in positions}
    prior = [_number(by_symbol[a]["weight"]) for a in assets]
    if any(x < 0 for x in prior) or abs(math.fsum(prior) - 1.0) > 1e-8:
        raise ValueError("book weights incomplete/unfunded")
    # Every book holding, including CASH, needs independently reconcilable
    # value. Previously omitting ONE market_value bypassed *all* reconciliation
    # while still allowing a forged weight/total to pass the advisory screen.
    if any("market_value" not in p for p in positions):
        raise ValueError("incomplete portfolio market values")
    values = [_number(p["market_value"]) for p in positions]
    if any(v < 0 for v in values):
        raise ValueError("negative position/cash value")
    # USD market value alone does not prove owned inventory: a risky symbol
    # with missing/negative/nonfinite shares must not pass this book screen.
    # CASH is a balance and does not require equity-style share quantity.
    for position, value in zip(positions, values):
        if position["ticker"] == "CASH":
            continue
        quantity = _number(position["quantity"])
        if quantity < 0 or (value > 0 and quantity <= 0):
            raise ValueError("invalid owned risky asset share quantity")
    total = _number(book["total_market_value"])
    if abs(math.fsum(values) - total) > max(0.01, total * 1e-8):
        raise ValueError("position values do not reconcile with total")
    if any(abs(v / total - w) > 1e-7 for v, w in zip(values, prior)):
        raise ValueError("position weights do not match market values")
    return prior


def _scenario_coverage_reasons(scenarios: dict, n_rows: int) -> list[str]:
    """Check that declared historical and stress rows account for every row.

    Main's screen accepts a matrix with no declared counts. When a producer
    (such as rfa-scenarios) declares them, they must be exact JSON integers,
    never bool, text or float, and must account for every row. This is a
    consistency check only; it does not attest any provider source.
    """
    reasons: list[str] = []
    if scenarios.get("source") == "policy_stress_only":
        reasons.append("missing_historical_returns")
    if "historical_count" not in scenarios and "stress_count" not in scenarios:
        return reasons
    n_hist = scenarios.get("historical_count")
    n_stress = scenarios.get("stress_count", 0)
    if (
        type(n_hist) is not int
        or n_hist < 1
        or type(n_stress) is not int
        or n_stress < 0
        or n_hist + n_stress != n_rows
    ):
        reasons.append("inconsistent_historical_scenario_coverage")
    return reasons


def _mapping_or_deny(value: object, reason: str, reasons: list[str]) -> dict:
    """Normalize untrusted nested document structure without approving it."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        reasons.append(reason)
        return {}
    return value


def _axiom_reasons(doc: dict, reasons: list[str]) -> list[str] | None:
    """Add blocking reasons from an optional axioms section.

    Axioms can only add blocking reasons. They never clear another gate
    reason, and warn-level findings stay outside the reason codes.
    """
    if "axioms" not in doc:
        return None
    section = doc["axioms"]
    if not isinstance(section, dict):
        reasons.append("malformed_axioms")
        return []
    if section.get("status") != "ready":
        reasons.append("axioms_invalid")
    violations = section.get("violations", [])
    if not isinstance(violations, list) or len(violations) > 1000:
        reasons.append("malformed_axioms")
        return []
    warnings: list[str] = []
    for item in violations:
        if (
            not isinstance(item, dict)
            or type(item.get("id")) is not str
            or not item["id"].strip()
            or len(item["id"]) > 128
        ):
            reasons.append("malformed_axioms")
            continue
        if item.get("severity") == "warn":
            warnings.append(item["id"])
        else:
            # Unknown severities fail closed as blocking.
            reasons.append(f"axiom_violation:{item['id']}")
    return sorted(set(warnings))


def apply(doc: dict) -> dict:
    """Fail-closed advisory screen; ALL outputs are non-authorizing."""
    if not isinstance(doc, dict):
        raise TypeError("advisory gate requires a document mapping")
    out = deepcopy(doc)
    reasons: list[str] = []
    proposal = _mapping_or_deny(doc.get("proposal"), "malformed_proposal", reasons)
    policy = _mapping_or_deny(doc.get("policy"), "malformed_policy", reasons)
    allocation = _mapping_or_deny(
        policy.get("allocation", policy), "malformed_allocation_policy", reasons
    )
    controls = _mapping_or_deny(policy.get("gate"), "malformed_gate_controls", reasons)
    tax_costs = _mapping_or_deny(doc.get("tax_costs"), "malformed_tax_costs", reasons)
    tax_eval = _mapping_or_deny(
        tax_costs.get("evaluation"), "malformed_tax_evaluation", reasons
    )
    configured = policy.get("final_target_risk")
    screen: dict = {
        "numeric_screen_passed": False,
        "new_risk_authorized": False,
        "broker_execution_allowed": False,
        "reason_codes": ["missing_final_target_policy"],
        "metrics": {},
    }
    classification = "unclassified"
    turnover: float | None = None
    benefit: float | None = None
    repaired: list[str] = []
    budget = allocation.get("es_budget")
    try:
        bounds = FinalTargetRiskPolicy.model_validate(configured)
    except (ValidationError, ValueError, TypeError):
        bounds = None
        reasons.append("missing_or_invalid_final_target_policy")
    if proposal.get("status") != "candidate":
        reasons.append("proposal_not_candidate")
    if (
        proposal.get("signal_source") in UNAPPROVED_SIGNAL_SOURCES
        or proposal.get("research_alpha") is True
    ):
        reasons.append("unapproved_research_alpha")
    # Missing cost receipts are UNKNOWN, not valid $0 research economics.
    # Present (including malformed) evaluations are handled by the strict
    # numeric component reconciler below; never silently waive it.
    missing_cost = candidate_cost_receipt_gap(proposal, doc.get("tax_costs"))
    if missing_cost is not None:
        reasons.append(missing_cost)
    if budget is None:
        reasons.append("missing_es_budget")
    else:
        try:
            if _number(budget) < 0 or _number(budget) > 1:
                raise ValueError("bad budget")
        except ValueError:
            reasons.append("invalid_es_budget")
    try:
        if bounds is not None:
            assets = proposal["assets"]
            weights = proposal["weights"]
            scenarios = doc["scenarios"]
            if not isinstance(scenarios, dict) or scenarios.get("assets") != assets:
                reasons.append("scenario_asset_mismatch")
                returns = []
            else:
                returns = scenarios["returns"]
                if type(returns) is list:
                    reasons.extend(_scenario_coverage_reasons(scenarios, len(returns)))
            screen = assess_final_target(
                assets=assets,
                weights=weights,
                scenarios=returns,
                quotes=_quotes(doc.get("quotes"), assets),
                decision_asof=doc["asof"],
                policy=bounds,
                reported_cvar_loss=proposal.get("cvar"),
            )
            reasons.extend(
                code
                for code in screen["reason_codes"]
                if code != "numeric_screen_only_independent_approval_required"
            )
            if (
                allocation.get("alpha") is not None
                and abs(_number(allocation["alpha"]) - bounds.tail_confidence) > 1e-12
            ):
                reasons.append("tail_confidence_policy_mismatch")
            empirical = screen["metrics"].get("empirical_cvar_loss")
            if (
                budget is not None
                and empirical is not None
                and empirical > _number(budget) + 1e-12
            ):
                reasons.append("es_budget_exceeded")
            # A mutable constraint_status field is not independent proof.
            # Re-check the exact final weights against the hard limits.
            rechecked = verify_constraints(doc).get("proposal") or {}
            if (
                rechecked.get("status") != "candidate"
                or rechecked.get("constraint_status") != "passed"
            ):
                reasons.append("hard_constraints_rejected_on_recheck")
            cutoff = _time(doc["asof"])
            prior = _book_prior(doc, assets, cutoff)
            new_weights = [_number(w) for w in weights]
            turnover = math.fsum(abs(w - p) for w, p in zip(new_weights, prior))
            if (
                proposal.get("turnover") is not None
                and abs(_number(proposal["turnover"]) - turnover) > 1e-8
            ):
                reasons.append("reported_turnover_mismatch")
            cap = controls.get("turnover_cap", allocation.get("turnover_cap"))
            if cap is not None and turnover > _number(cap) + 1e-12:
                reasons.append("turnover_cap_exceeded")
            risky = [i for i, asset in enumerate(assets) if asset != "CASH"]
            classification = (
                "de_risk_only"
                if all(new_weights[i] <= prior[i] + 1e-9 for i in risky)
                else "risk_increase_or_rotation"
            )
            band = controls.get("no_trade_band", allocation.get("no_trade_band", 0.0))
            band = _number(band) if band is not None else 0.0
            if band < 0 or band > 1:
                reasons.append("invalid_no_trade_band")
            elif all(abs(w - p) <= band for w, p in zip(new_weights, prior)):
                reasons.append("inside_no_trade_band")
    except (KeyError, ValueError, TypeError, OverflowError, IndexError):
        reasons.append("missing_or_invalid_final_target_evidence")
    if controls.get("halt_new_risk") is not False:
        reasons.append("new_risk_halt_not_explicitly_cleared")
    if "evaluation" in tax_costs:
        # An explicitly supplied tax evaluation is untrusted: no falsy
        # zero substitution and no acceptance of a total below its own
        # stated tax + trading costs. This checks local arithmetic only.
        try:
            if not isinstance(tax_eval, dict):
                raise ValueError("tax evaluation must be a mapping")  # noqa: TRY004
            blocked = tax_eval["blocked_sales"]
            if (
                not isinstance(blocked, list)
                or len(blocked) > 1000
                or any(
                    type(symbol) is not str or not symbol.strip() for symbol in blocked
                )
                or len(set(blocked)) != len(blocked)
            ):
                raise ValueError("invalid blocked tax-lot symbols")
            if blocked:
                # A blocked sale is never an executable candidate; the
                # tax evaluator intentionally leaves its estimates null.
                reasons.append("tax_lot_data_missing_for_sale")
            else:
                estimated_tax = _number(tax_eval["estimated_tax"])
                trading_cost = _number(tax_eval["estimated_trading_cost"])
                all_in = _number(tax_eval["estimated_all_in_cost"])
                if min(estimated_tax, trading_cost, all_in) < 0:
                    raise ValueError("negative tax or trading cost")
                if abs(all_in - math.fsum([estimated_tax, trading_cost])) > 0.01:
                    reasons.append("tax_cost_components_do_not_reconcile")
                # A trade that puts a broken limit right is needed whatever it earns.
                # Every other check on it still holds.
                repaired = repairs(doc)
                if all_in > 0 and not repaired:
                    benefit = improvement(doc)
                    total = _number((doc.get("book") or {})["total_market_value"])
                    benefit_notional = benefit * total
                    required_notional = 2.0 * all_in
                    if not math.isfinite(benefit_notional) or not math.isfinite(
                        required_notional
                    ):
                        raise ValueError("overflowed modeled tax cost or benefit")
                    if benefit_notional < required_notional:
                        reasons.append("benefit_less_than_2x_all_in_cost")
        except (KeyError, ValueError, TypeError, OverflowError, AttributeError):
            reasons.append("invalid_tax_or_benefit_evidence")
    axiom_warnings = _axiom_reasons(doc, reasons)
    checks_passed = (
        not reasons
        and bool(screen["numeric_screen_passed"])
        and proposal.get("status") == "candidate"
    )
    # Never forward caller-written top-level authority aliases.
    out["broker_execution_allowed"] = False
    out["new_risk_authorized"] = False
    for node in ("order_plan", "execution_gate"):
        if isinstance(out.get(node), dict):
            out[node]["broker_execution_allowed"] = False
            out[node]["new_risk_authorized"] = False
            if node == "order_plan":
                out[node]["order_submission_authorized"] = False
    out["gate"] = {
        "schema": "rfa/advisory-final-target-gate/1",
        "act": False,
        "research_risk_screen_passed": checks_passed,
        "new_risk_authorized": False,
        "broker_execution_allowed": False,
        "candidate_classification": classification,
        "mode": "de_risk_review_only"
        if classification == "de_risk_only"
        else "block_new_risk",
        "reason_codes": sorted(set(reasons)) or ["independent_approval_required"],
        "es_budget": budget,
        "recomputed_turnover": turnover,
        "expected_improvement": benefit,
        "cost_hurdle_waived_for": repaired,
        "recomputed_cvar": screen["metrics"].get("empirical_cvar_loss"),
        "final_target_screen": screen,
        "scenario_source_truth_attested": False,
        "quote_source_truth_attested": False,
    }
    if axiom_warnings is not None:
        out["gate"]["axiom_warnings"] = axiom_warnings
    return out
