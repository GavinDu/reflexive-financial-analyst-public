"""Exact GitHub gate plus exact risk assessor, CPython 3.13.5 local only."""

from __future__ import annotations

from copy import deepcopy

import pytest

from rfa.gate import apply as gate


def doc():
    return {
        "schema": "rfa/1",
        "asof": "2026-11-06T15:00:00Z",
        "book": {
            "asof": "2026-11-06T14:55:00Z",
            "total_market_value": 10000.0,
            "positions": [
                {
                    "ticker": "SPY",
                    "weight": 0.6,
                    "quantity": 60,
                    "market_value": 6000.0,
                },
                {
                    "ticker": "GLD",
                    "weight": 0.2,
                    "quantity": 10,
                    "market_value": 2000.0,
                },
                {"ticker": "CASH", "weight": 0.2, "market_value": 2000.0},
            ],
        },
        "policy": {
            "allocation": {"es_budget": 0.1, "alpha": 0.95},
            "gate": {"halt_new_risk": False},
            "final_target_risk": {
                "min_cash_weight": 0.1,
                "max_single_risky_weight": 0.8,
                "max_gross_leverage": 1.0,
                "max_scenario_cvar_loss": 0.1,
                "tail_confidence": 0.95,
                "max_quote_age_seconds": 900,
                "min_scenarios": 20,
            },
        },
        "scenarios": {
            "assets": ["SPY", "GLD", "CASH"],
            "returns": [[-0.03, -0.02, 0.0] for _ in range(3)]
            + [[0.01, 0.01, 0.0] for _ in range(37)],
        },
        "quotes": {
            "SPY": {"bid": 99.95, "ask": 100.05, "asof": "2026-11-06T14:59:00Z"},
            "GLD": {"bid": 199.95, "ask": 200.05, "asof": "2026-11-06T14:59:00Z"},
        },
        "proposal": {
            "status": "candidate",
            "assets": ["SPY", "GLD", "CASH"],
            "weights": [0.5, 0.3, 0.2],
            "expected_benefit": 0.02,
        },
        "tax_costs": {
            "evaluation": {
                "estimated_tax": 20.0,
                "estimated_trading_cost": 10.0,
                "estimated_all_in_cost": 30.0,
                "blocked_sales": [],
            }
        },
        "gate": {"act": True, "broker_execution_allowed": True},
    }


@pytest.mark.parametrize("variant", ["none", "missing", "empty"])
def test_real_gate_without_cost_section_keeps_main_behaviour(variant):
    d = doc()
    if variant == "none":
        d["tax_costs"] = None
    elif variant == "missing":
        d.pop("tax_costs")
    else:
        d["tax_costs"] = {}
    g = gate(d)["gate"]
    assert "missing_tax_cost_evaluation" not in g["reason_codes"]
    assert g["broker_execution_allowed"] is False


@pytest.mark.parametrize("variant", ["list", "boolean", "no_eval"])
def test_real_gate_refuses_candidate_without_evaluation(variant):
    d = doc()
    if variant == "list":
        d["tax_costs"] = []
    elif variant == "boolean":
        d["tax_costs"] = False
    else:
        d["tax_costs"] = {"not_evaluation": {}}
    original = deepcopy(d)
    result = gate(d)
    assert d == original
    g = result["gate"]
    assert not g["research_risk_screen_passed"]
    assert "missing_tax_cost_evaluation" in g["reason_codes"]
    assert g["act"] is False and g["broker_execution_allowed"] is False
    assert result["broker_execution_allowed"] is False


@pytest.mark.parametrize("bad", [False, None, [], "", {}, 0, True])
def test_real_gate_rejects_present_invalid_evaluation(bad):
    d = doc()
    d["tax_costs"]["evaluation"] = bad
    g = gate(d)["gate"]
    assert not g["research_risk_screen_passed"]
    assert "invalid_tax_or_benefit_evidence" in g["reason_codes"]


def test_real_gate_accepts_honest_positive_numeric_cost_as_research_only():
    d = doc()
    before = deepcopy(d)
    g = gate(d)["gate"]
    assert d == before
    assert g["research_risk_screen_passed"] is True
    assert g["broker_execution_allowed"] is False and g["act"] is False


def test_real_gate_accepts_honest_numeric_zero_without_fabricated_benefit():
    d = doc()
    d["proposal"].pop("expected_benefit")
    d["tax_costs"]["evaluation"].update(
        estimated_tax=0.0, estimated_trading_cost=0.0, estimated_all_in_cost=0.0
    )
    g = gate(d)["gate"]
    assert g["research_risk_screen_passed"] is True
    assert g["broker_execution_allowed"] is False


def test_real_gate_forged_zero_all_in_with_actual_cost_denied():
    d = doc()
    d["tax_costs"]["evaluation"]["estimated_all_in_cost"] = 0.0
    g = gate(d)["gate"]
    assert not g["research_risk_screen_passed"]
    assert "tax_cost_components_do_not_reconcile" in g["reason_codes"]


def test_real_gate_non_candidate_cannot_use_missing_evaluation_to_pass():
    d = doc()
    d["proposal"]["status"] = "not_candidate"
    d.pop("tax_costs")
    g = gate(d)["gate"]
    assert not g["research_risk_screen_passed"]
    assert "proposal_not_candidate" in g["reason_codes"]
    assert g["broker_execution_allowed"] is False
