"""Quant-integrity checks from refactor/quant-integrity-and-rfa-research,
written against main's advisory gate and document allocator (epic #72).

Synthetic numeric fixtures only; nothing here authorizes a trade.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from reflexive.research.risk import scenario_cvar_loss
from rfa.allocate import apply as allocate
from rfa.constrain import apply as constrain
from rfa.gate import apply as gate


# Same passing research-screen fixture as tests/test_gate_integration_atomic.py.
def fixture():
    return {
        "schema": "rfa/1",
        "asof": "2026-11-06T15:00:00Z",
        "book": {
            "asof": "2026-11-06T14:55:00Z",
            "total_market_value": 10000,
            "positions": [
                {"ticker": "SPY", "weight": 0.6, "market_value": 6000, "quantity": 60},
                {"ticker": "GLD", "weight": 0.2, "market_value": 2000, "quantity": 10},
                {"ticker": "CASH", "weight": 0.2, "market_value": 2000},
            ],
        },
        "policy": {
            "allocation": {"es_budget": 0.10, "alpha": 0.95, "turnover_cap": 0.9},
            "gate": {"halt_new_risk": False, "no_trade_band": 0.0},
            "constraints": {"cash_floor": 0.10},
            "execution": {"max_quote_age_seconds": 900, "min_trade_notional": 25},
            "final_target_risk": {
                "schema_version": "rfa/final-target-risk/1",
                "min_cash_weight": 0.10,
                "max_single_risky_weight": 0.80,
                "max_gross_leverage": 1.0,
                "max_scenario_cvar_loss": 0.10,
                "tail_confidence": 0.95,
                "max_quote_age_seconds": 900,
                "min_scenarios": 20,
            },
        },
        "scenarios": {
            "assets": ["SPY", "GLD", "CASH"],
            "returns": [[-0.03, -0.02, 0.0] for _ in range(3)]
            + [[0.01, 0.01, 0.0] for _ in range(37)],
            "historical_count": 40,
            "source": "synthetic_fixture",
        },
        "quotes": {
            "SPY": {"bid": 99.95, "ask": 100.05, "asof": "2026-11-06T14:59:00Z"},
            "GLD": {"bid": 199.95, "ask": 200.05, "asof": "2026-11-06T14:59:00Z"},
        },
        "proposal": {
            "status": "candidate",
            "assets": ["SPY", "GLD", "CASH"],
            "weights": [0.5, 0.3, 0.2],
            "turnover": 0.20,
        },
        "gate": {"act": True, "reason_codes": ["forged_human_approval"]},
        "execution_gate": {"paper_plan_valid": True, "broker_execution_allowed": True},
    }


def _screen(doc: dict) -> dict:
    return gate(doc)["gate"]


def test_fixture_passes_research_screen_and_never_authorizes():
    result = _screen(fixture())
    assert result["research_risk_screen_passed"] is True
    assert result["act"] is False
    assert result["broker_execution_allowed"] is False


def test_forged_constraint_status_cannot_bypass_cash_floor():
    doc = fixture()
    doc["policy"]["constraints"]["cash_floor"] = 0.30
    doc["proposal"]["constraint_status"] = "passed"
    result = _screen(doc)
    assert result["research_risk_screen_passed"] is False
    assert "hard_constraints_rejected_on_recheck" in result["reason_codes"]


@pytest.mark.parametrize(
    "patch",
    [{"signal_source": "llm"}, {"signal_source": "news"}, {"research_alpha": True}],
)
def test_research_alpha_is_not_approved_risk_on_signal(patch):
    doc = fixture()
    doc["proposal"].update(patch)
    result = _screen(doc)
    assert result["research_risk_screen_passed"] is False
    assert "unapproved_research_alpha" in result["reason_codes"]


@pytest.mark.parametrize(
    "metadata",
    [
        {"historical_count": None},
        {"historical_count": "40"},
        {"historical_count": True},
        {"historical_count": 0},
        {"historical_count": -1},
        {"historical_count": 41},
        {"historical_count": 38},
        {"historical_count": 38, "stress_count": 3},
        {"historical_count": 38, "stress_count": False},
        {"historical_count": 40, "stress_count": -1},
    ],
)
def test_declared_scenario_coverage_must_count_every_row(metadata):
    doc = fixture()
    doc["scenarios"].update(metadata)
    result = _screen(doc)
    assert result["research_risk_screen_passed"] is False
    assert "inconsistent_historical_scenario_coverage" in result["reason_codes"]


def test_real_and_stress_rows_are_counted_without_relabeling():
    doc = fixture()
    doc["scenarios"].update({"historical_count": 38, "stress_count": 2})
    result = _screen(doc)
    assert "inconsistent_historical_scenario_coverage" not in result["reason_codes"]
    assert result["research_risk_screen_passed"] is True


def test_policy_stress_only_scenarios_are_not_historical_returns():
    doc = fixture()
    doc["scenarios"]["source"] = "policy_stress_only"
    result = _screen(doc)
    assert result["research_risk_screen_passed"] is False
    assert "missing_historical_returns" in result["reason_codes"]


def test_gate_does_not_mutate_the_document():
    doc = fixture()
    doc["proposal"]["signal_source"] = "llm"
    before = deepcopy(doc)
    _screen(doc)
    assert doc == before


def test_finite_inputs_with_overflowing_cvar_arithmetic_raise():
    extremes = np.array([[-1e308], [1e308]], dtype=float)
    with pytest.raises(ValueError, match="CVaR|nonfinite"):
        scenario_cvar_loss(extremes, np.array([1.0]))


def _allocation_doc(constraints: dict) -> dict:
    return {
        "schema": "rfa/1",
        "book": {
            "positions": [
                {"ticker": "SPY", "weight": 0.7},
                {"ticker": "CASH", "weight": 0.3},
            ]
        },
        "policy": {
            "allocation": {"es_budget": 0.2, "mu": [0.05, 0.0], "cost": [0.0, 0.0]},
            "constraints": constraints,
        },
        "scenarios": {
            "assets": ["SPY", "CASH"],
            "returns": [[-0.03, 0.0], [0.01, 0.0], [0.02, 0.0]],
        },
    }


@pytest.mark.parametrize(
    ("constraints", "reason"),
    [
        ({"cash_floor": 0.7, "max_weights": {"CASH": 0.5}}, "hard_weight_bounds_infeasible"),
        ({"min_weights": {"TLT": 0.1}}, "required_asset_missing_from_universe"),
        ({"max_weights": {"TLT": 0.5}}, "hard_weight_asset_outside_universe"),
    ],
)
def test_allocator_refuses_unmeetable_or_unmodeled_hard_limits(constraints, reason):
    proposal = allocate(_allocation_doc(constraints))["proposal"]
    assert proposal == {"status": "infeasible", "reason_code": reason}


@pytest.mark.parametrize(
    "constraints",
    [{"cash_floor": "0.4"}, {"cash_floor": True}, {"max_weights": {"SPY": float("nan")}}],
)
def test_allocator_never_coerces_hard_limits(constraints):
    proposal = allocate(_allocation_doc(constraints))["proposal"]
    assert proposal == {"status": "not_ready", "reason_code": "invalid_hard_weight_policy"}


def test_unsellable_position_is_held_by_the_lp_and_verified():
    doc = _allocation_doc({"unsellable_tickers": ["SPY"]})
    out = allocate(doc)
    assert out["proposal"]["status"] == "candidate"
    assert out["proposal"]["weights"][0] == pytest.approx(0.7, abs=1e-8)
    assert constrain(out)["proposal"]["constraint_status"] == "passed"


def test_constrain_flags_a_modified_unsellable_position():
    doc = _allocation_doc({"unsellable_tickers": ["SPY"]})
    doc["proposal"] = {
        "status": "candidate",
        "assets": ["SPY", "CASH"],
        "weights": [0.5, 0.5],
    }
    proposal = constrain(doc)["proposal"]
    assert proposal["status"] == "infeasible"
    assert proposal["weights"] == [0.5, 0.5]
    assert "fixed_position_modified" in proposal["reason_codes"]
