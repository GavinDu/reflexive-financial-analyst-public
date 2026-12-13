"""#470 zero and tiny positive CVaR limits must be enforced exactly."""

from __future__ import annotations

from math import nextafter

import pytest

from reflexive.research.final_target_risk import (
    FinalTargetRiskPolicy,
    assess_final_target,
)

MIN_SUBNORMAL = float.fromhex("0x0.0000000000001p-1022")


def screen(loss: float, ceiling: float) -> dict:
    policy = FinalTargetRiskPolicy(
        min_cash_weight=0.0,
        max_single_risky_weight=1.0,
        max_gross_leverage=1.0,
        max_scenario_cvar_loss=ceiling,
        tail_confidence=0.95,
        max_quote_age_seconds=60,
        min_scenarios=20,
    )
    result = assess_final_target(
        assets=["SPY", "CASH"],
        weights=[1.0, 0.0],
        scenarios=[[-loss, 0.0]] * 40,
        quotes={"SPY": {"price": 100.0, "observed_at": "2026-11-19T12:00:00Z"}},
        decision_asof="2026-11-19T12:00:30Z",
        policy=policy,
    )
    assert result["broker_execution_allowed"] is False
    assert result["new_risk_authorized"] is False
    assert result["scenario_source_truth_attested"] is False
    assert result["quote_source_truth_attested"] is False
    return result


@pytest.mark.parametrize(
    "loss,ceiling",
    [
        (MIN_SUBNORMAL, 0.0),
        (1e-13, 0.0),
        (1.1e-14, 1e-14),
        (nextafter(0.125, 1.0), 0.125),
    ],
)
def test_any_measured_cvar_above_budget_must_block(loss, ceiling):
    report = screen(loss, ceiling)
    assert report["numeric_screen_passed"] is False
    assert report["metrics"]["empirical_cvar_loss"] > ceiling
    assert "empirical_cvar_budget_breached" in report["reason_codes"]


@pytest.mark.parametrize(
    "loss,ceiling",
    [
        (0.0, 0.0),
        (MIN_SUBNORMAL, MIN_SUBNORMAL),
        (0.125, 0.125),
        (0.0625, 0.125),
    ],
)
def test_exact_budget_equality_or_lower_still_passes_numeric_screen(loss, ceiling):
    report = screen(loss, ceiling)
    assert report["numeric_screen_passed"] is True
    assert report["metrics"]["empirical_cvar_loss"] <= ceiling
    assert report["reason_codes"] == [
        "numeric_screen_only_independent_approval_required"
    ]


def test_zero_risk_budget_is_not_a_positive_epsilon_spending_allowance():
    denied = screen(MIN_SUBNORMAL, 0.0)
    allowed = screen(0.0, 0.0)
    assert denied["metrics"]["empirical_cvar_loss"] == MIN_SUBNORMAL
    assert denied["reason_codes"] == ["empirical_cvar_budget_breached"]
    assert allowed["numeric_screen_passed"]
