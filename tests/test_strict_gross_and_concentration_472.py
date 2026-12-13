"""#472 independently enforce literal gross and single-name policy ceilings."""

from __future__ import annotations

from math import nextafter

import pytest

from reflexive.research.final_target_risk import (
    FinalTargetRiskPolicy,
    assess_final_target,
)


def screen(weights, *, max_single: float = 0.8) -> dict:
    pol = FinalTargetRiskPolicy(
        min_cash_weight=0.1,
        max_single_risky_weight=max_single,
        max_gross_leverage=1.0,
        max_scenario_cvar_loss=0.1,
        tail_confidence=0.95,
        max_quote_age_seconds=60,
        min_scenarios=20,
    )
    result = assess_final_target(
        assets=["SPY", "CASH"],
        weights=weights,
        scenarios=[[0.0, 0.0]] * 40,
        quotes={"SPY": {"price": 100.0, "observed_at": "2026-11-19T12:00:00Z"}},
        decision_asof="2026-11-19T12:00:30Z",
        policy=pol,
    )
    assert result["broker_execution_allowed"] is False
    assert result["new_risk_authorized"] is False
    assert result["scenario_source_truth_attested"] is False
    assert result["quote_source_truth_attested"] is False
    return result


@pytest.mark.parametrize(
    "weights",
    [
        [0.6, 0.40000000000001],
        [0.6, 0.4000000000001],
    ],
)
def test_any_finite_gross_excess_over_bound_rejected(weights):
    result = screen(weights)
    assert result["metrics"]["gross_leverage"] > 1.0
    assert "gross_leverage_limit_breached" in result["reason_codes"]
    assert result["numeric_screen_passed"] is False


@pytest.mark.parametrize(
    "risky",
    [
        nextafter(0.5, 1.0),
        0.5 + 1e-13,
    ],
)
def test_any_finite_single_name_excess_over_bound_rejected(risky):
    result = screen([risky, 1.0 - risky], max_single=0.5)
    assert result["metrics"]["max_risky_weight"] > 0.5
    assert "concentration_limit_breached" in result["reason_codes"]
    assert result["numeric_screen_passed"] is False


def test_exact_binary_exposure_boundaries_still_valid_as_numeric_screen():
    same = screen([0.5, 0.5], max_single=0.5)
    assert same["metrics"]["gross_leverage"] == 1.0
    assert same["metrics"]["max_risky_weight"] == 0.5
    assert same["numeric_screen_passed"] is True
    assert same["reason_codes"] == ["numeric_screen_only_independent_approval_required"]


def test_large_clear_violation_still_reports_both_independent_risk_reasons():
    report = screen([0.9001, 0.1001], max_single=0.8)
    assert "gross_leverage_limit_breached" in report["reason_codes"]
    assert "concentration_limit_breached" in report["reason_codes"]
    assert report["numeric_screen_passed"] is False


def test_exact_cvar_budget_checks_are_not_changed_by_position_guard():
    result = screen([0.5, 0.5], max_single=0.6)
    assert result["metrics"]["empirical_cvar_loss"] == 0.0
    assert result["numeric_screen_passed"] is True
