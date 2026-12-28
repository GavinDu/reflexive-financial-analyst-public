"""#211: candidate tax/trading costs are typed, reconciled and never free by truthiness.

Synthetic local research economics only; no original tax lot, tax law or broker receipt.
"""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from rfa.gate import apply as gate

ROOT = Path(__file__).resolve().parents[1]


def _document():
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


def test_honest_cost_screen_is_numeric_only_and_stable():
    doc = _document()
    before = deepcopy(doc)
    out = gate(doc)["gate"]
    assert doc == before
    assert out["research_risk_screen_passed"] is True
    assert out["reason_codes"] == ["independent_approval_required"]
    assert out["act"] is False
    assert out["broker_execution_allowed"] is False
    assert out["new_risk_authorized"] is False


@pytest.mark.parametrize(
    "bad",
    [
        False,
        True,
        "",
        None,
        "30",
        float("nan"),
        float("inf"),
        -1.0,
    ],
)
def test_falsy_and_coerced_all_in_cost_fails_closed(bad):
    doc = _document()
    doc["tax_costs"]["evaluation"]["estimated_all_in_cost"] = bad
    out = gate(doc)["gate"]
    assert out["research_risk_screen_passed"] is False
    assert (
        "invalid_tax_or_benefit_evidence" in out["reason_codes"]
        or "tax_cost_components_do_not_reconcile" in out["reason_codes"]
    )
    assert out["broker_execution_allowed"] is False


@pytest.mark.parametrize(
    "field,bad",
    [
        ("estimated_tax", False),
        ("estimated_tax", "20"),
        ("estimated_tax", -1.0),
        ("estimated_trading_cost", True),
        ("estimated_trading_cost", float("nan")),
        ("estimated_trading_cost", -1.0),
    ],
)
def test_component_costs_are_not_converted_or_ignored(field, bad):
    doc = _document()
    doc["tax_costs"]["evaluation"][field] = bad
    out = gate(doc)["gate"]
    assert out["research_risk_screen_passed"] is False
    assert "invalid_tax_or_benefit_evidence" in out["reason_codes"]


@pytest.mark.parametrize("all_in", [0.0, 5.0, 20.0, 90.0])
def test_underspecified_total_cannot_hide_real_tax_and_trading(all_in):
    doc = _document()
    doc["tax_costs"]["evaluation"]["estimated_all_in_cost"] = all_in
    out = gate(doc)["gate"]
    assert "tax_cost_components_do_not_reconcile" in out["reason_codes"]
    assert out["research_risk_screen_passed"] is False


@pytest.mark.parametrize(
    "benefit", [None, False, True, "", "0.02", float("nan"), float("inf")]
)
def test_positive_cost_requires_valid_numeric_economic_benefit(benefit):
    doc = _document()
    doc["proposal"]["expected_benefit"] = benefit
    out = gate(doc)["gate"]
    assert out["research_risk_screen_passed"] is False
    assert "invalid_tax_or_benefit_evidence" in out["reason_codes"]


@pytest.mark.parametrize("benefit", [0.005, 0.0, -0.01])
def test_twice_all_in_cost_compared_to_actual_nav_and_benefit(benefit):
    doc = _document()
    doc["proposal"]["expected_benefit"] = benefit
    out = gate(doc)["gate"]
    assert "benefit_less_than_2x_all_in_cost" in out["reason_codes"]
    assert out["research_risk_screen_passed"] is False


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        {"blocked_sales": []},
        {"blocked_sales": False},
        {"blocked_sales": "SPY"},
        {"blocked_sales": ["SPY", "SPY"]},
        {"blocked_sales": [True]},
    ],
)
def test_malformed_or_partial_evaluation_cannot_be_treated_as_no_cost(bad):
    doc = _document()
    doc["tax_costs"]["evaluation"] = bad
    out = gate(doc)["gate"]
    assert out["research_risk_screen_passed"] is False
    assert "invalid_tax_or_benefit_evidence" in out["reason_codes"]


def test_explicit_blocked_sale_requires_review_even_if_estimates_absent():
    doc = _document()
    doc["tax_costs"]["evaluation"] = {
        "blocked_sales": ["SPY"],
        "estimated_tax": None,
        "estimated_trading_cost": 10.0,
        "estimated_all_in_cost": None,
    }
    out = gate(doc)["gate"]
    assert "tax_lot_data_missing_for_sale" in out["reason_codes"]
    assert out["research_risk_screen_passed"] is False
    assert out["broker_execution_allowed"] is False


def test_real_zero_cost_needs_no_invented_benefit():
    doc = _document()
    doc["tax_costs"]["evaluation"] = {
        "estimated_tax": 0.0,
        "estimated_trading_cost": 0.0,
        "estimated_all_in_cost": 0.0,
        "blocked_sales": [],
    }
    doc["proposal"].pop("expected_benefit")
    result = gate(doc)["gate"]
    assert result["research_risk_screen_passed"] is True
    assert result["broker_execution_allowed"] is False


def test_real_cli_parity_with_direct_api_for_reconciled_tax_cost():
    doc = _document()
    cli = subprocess.run(
        [sys.executable, "scripts/rfa-gate"],
        input=json.dumps(doc),
        text=True,
        capture_output=True,
        cwd=ROOT,
        timeout=15,
        check=True,
    )
    assert json.loads(cli.stdout) == gate(doc)


def test_finite_inputs_whose_multiplication_overflows_cannot_pass_economic_gate():
    doc = _document()
    doc["proposal"]["expected_benefit"] = 1e308
    out = gate(doc)["gate"]
    assert out["research_risk_screen_passed"] is False
    assert "invalid_tax_or_benefit_evidence" in out["reason_codes"]
    assert out["broker_execution_allowed"] is False


def test_huge_finite_tax_bill_that_doubles_to_inf_is_not_valid_economics():
    doc = _document()
    doc["tax_costs"]["evaluation"].update(
        estimated_tax=1e308,
        estimated_trading_cost=0.0,
        estimated_all_in_cost=1e308,
    )
    out = gate(doc)["gate"]
    assert out["research_risk_screen_passed"] is False
    assert "invalid_tax_or_benefit_evidence" in out["reason_codes"]
    assert out["broker_execution_allowed"] is False


@pytest.mark.parametrize(
    "case", ["missing_tax_costs", "missing_evaluation", "zero", "blocked", "invalid"]
)
def test_cli_parity_including_absent_and_untrusted_economics(case):
    """The CLI must not accept missing costs that the direct API refuses."""
    document = _document()
    if case == "missing_tax_costs":
        document.pop("tax_costs")
    elif case == "missing_evaluation":
        document["tax_costs"] = {"sell_blocked_tickers": []}
    elif case == "zero":
        document["tax_costs"]["evaluation"].update(
            estimated_tax=0.0,
            estimated_trading_cost=0.0,
            estimated_all_in_cost=0.0,
        )
        document["proposal"].pop("expected_benefit")
    elif case == "blocked":
        document["tax_costs"]["evaluation"].update(
            blocked_sales=["SPY"],
            estimated_tax=None,
            estimated_all_in_cost=None,
        )
    else:
        document["tax_costs"]["evaluation"]["estimated_all_in_cost"] = False
    before = deepcopy(document)
    cli = subprocess.run(
        [sys.executable, "scripts/rfa-gate"],
        input=json.dumps(document),
        text=True,
        capture_output=True,
        cwd=ROOT,
        timeout=15,
        check=True,
    )
    parsed = json.loads(cli.stdout)
    assert document == before
    assert parsed == gate(document)
    assert parsed["gate"]["act"] is False
    assert parsed["gate"]["broker_execution_allowed"] is False
    if case == "missing_tax_costs":
        # No tax/cost section keeps main's no-modeled-tax gate behaviour.
        assert "missing_tax_cost_evaluation" not in parsed["gate"]["reason_codes"]
    elif case == "missing_evaluation":
        assert "missing_tax_cost_evaluation" in parsed["gate"]["reason_codes"]
        assert parsed["gate"]["research_risk_screen_passed"] is False
    elif case == "zero":
        assert parsed["gate"]["research_risk_screen_passed"] is True
    else:
        assert parsed["gate"]["research_risk_screen_passed"] is False
