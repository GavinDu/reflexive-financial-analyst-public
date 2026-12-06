"""Skeptical numerical invariants for synthetic final-target scenario risk."""

from __future__ import annotations

from copy import deepcopy

import pytest
from pydantic import ValidationError

from reflexive.research.final_target_risk import (
    FinalTargetRiskPolicy,
    assess_final_target,
)


def policy(**overrides):
    values = {
        "min_cash_weight": 0.10,
        "max_single_risky_weight": 0.80,
        "max_gross_leverage": 1.0,
        "max_scenario_cvar_loss": 0.10,
        "tail_confidence": 0.95,
        "max_quote_age_seconds": 60,
        "min_scenarios": 20,
    }
    values.update(overrides)
    return FinalTargetRiskPolicy(**values)


def fixture(**overrides):
    values = {
        "assets": ["SPY", "CASH"],
        "weights": [0.60, 0.40],
        "scenarios": [[-0.10, 0.0] if i < 2 else [0.01, 0.0] for i in range(40)],
        "quotes": {"SPY": {"price": 100.0, "observed_at": "2026-11-12T12:00:00Z"}},
        "decision_asof": "2026-11-12T12:00:30Z",
        "policy": policy(),
    }
    values.update(overrides)
    return values


def screen(**overrides):
    return assess_final_target(**fixture(**overrides))


def test_good_synthetic_numeric_screen_never_approves_new_risk_or_broker():
    args = fixture()
    before = deepcopy(args)
    r = assess_final_target(**args)
    assert r["numeric_screen_passed"]
    assert r["metrics"]["empirical_cvar_loss"] == pytest.approx(0.06)
    assert r["reason_codes"] == ["numeric_screen_only_independent_approval_required"]
    assert r["new_risk_authorized"] is False
    assert r["broker_execution_allowed"] is False
    assert r["scenario_source_truth_attested"] is False
    assert r["quote_source_truth_attested"] is False
    assert args == before


def test_exact_fractional_discrete_cvar_boundary():
    # The worst two observations include one half-weighted boundary event:
    # 40 samples, alpha=.9625, tail mass=1.5, losses .5,.2,0... -> .4
    s = [[-0.5, 0.0], [-0.2, 0.0]] + [[0.0, 0.0] for _ in range(38)]
    result = screen(
        weights=[1.0, 0.0],
        scenarios=s,
        policy=policy(
            min_cash_weight=0.0,
            max_single_risky_weight=1.0,
            max_scenario_cvar_loss=0.5,
            tail_confidence=0.9625,
        ),
    )
    assert result["numeric_screen_passed"]
    assert result["metrics"]["empirical_cvar_loss"] == pytest.approx(0.4)


def test_forged_claim_is_detected_not_used_as_scenario_loss():
    s = [[-0.5, 0.0] for _ in range(40)]
    result = screen(scenarios=s, reported_cvar_loss=0.0)
    assert "reported_cvar_mismatch" in result["reason_codes"]
    assert "empirical_cvar_budget_breached" in result["reason_codes"]
    assert result["metrics"]["empirical_cvar_loss"] == pytest.approx(0.3)
    assert not result["numeric_screen_passed"]


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"weights": [0.95, 0.05]}, "cash_floor_breached"),
        ({"weights": [0.90, 0.10]}, "concentration_limit_breached"),
        ({"weights": [1.1, -0.1]}, "short_positions_not_supported"),
        ({"weights": [0.4, 0.4]}, "weights_not_fully_funded"),
        (
            {
                "quotes": {
                    "SPY": {"price": 100.0, "observed_at": "2026-11-11T12:00:00Z"}
                }
            },
            "stale_or_future_quote",
        ),
        (
            {
                "quotes": {
                    "SPY": {"price": 100.0, "observed_at": "2026-11-12T12:02:00Z"}
                }
            },
            "stale_or_future_quote",
        ),
        (
            {
                "quotes": {
                    "SPY": {
                        "price": float("nan"),
                        "observed_at": "2026-11-12T12:00:00Z",
                    }
                }
            },
            "invalid_or_missing_quote",
        ),
        ({"quotes": {}}, "invalid_final_target_inputs"),
        ({"weights": [float("nan"), 0.4]}, "invalid_final_target_inputs"),
        ({"weights": [float("inf"), 0.4]}, "invalid_final_target_inputs"),
        ({"weights": ["0.6", 0.4]}, "invalid_final_target_inputs"),
        ({"weights": [True, 0.4]}, "invalid_final_target_inputs"),
        ({"scenarios": [[0.01, 0.0]]}, "invalid_final_target_inputs"),
        (
            {"scenarios": [[float("inf"), 0.0] for _ in range(40)]},
            "invalid_final_target_inputs",
        ),
        (
            {"scenarios": [[0.01, 0.05] for _ in range(40)]},
            "invalid_final_target_inputs",
        ),
        ({"decision_asof": "2026-11-12T12:00:30"}, "invalid_final_target_inputs"),
        ({"assets": ["SPY", "SPY"]}, "invalid_final_target_inputs"),
        ({"assets": ["SPY"]}, "invalid_final_target_inputs"),
    ],
)
def test_adversarial_target_is_fail_closed(changes, reason):
    outcome = screen(**changes)
    assert reason in outcome["reason_codes"]
    assert not outcome["numeric_screen_passed"]
    assert outcome["new_risk_authorized"] is False
    assert outcome["broker_execution_allowed"] is False


@pytest.mark.parametrize(
    "bad",
    [
        {"max_scenario_cvar_loss": "0.1"},
        {"max_scenario_cvar_loss": float("nan")},
        {"max_quote_age_seconds": True},
        {"min_cash_weight": -1.0},
        {"tail_confidence": 0.5},
        {"max_single_risky_weight": 1.5},
        {"max_gross_leverage": 100.0},
        {"min_scenarios": 1},
    ],
)
def test_policy_strictly_rejects_forged_relaxed_bounds(bad):
    with pytest.raises(ValidationError):
        policy(**bad)


def test_model_copy_update_invalid_policy_rechecked_at_screen():
    policy_object = policy().model_copy(update={"max_scenario_cvar_loss": float("inf")})
    outcome = screen(policy=policy_object)
    assert not outcome["numeric_screen_passed"]
    assert "invalid_final_target_policy" in outcome["reason_codes"]
    assert outcome["broker_execution_allowed"] is False


def test_mismatched_claim_non_numeric_and_empty_risky_target():
    result = screen(reported_cvar_loss="zero")
    assert "reported_cvar_mismatch" in result["reason_codes"]
    cash_only = screen(weights=[0.0, 1.0])
    assert cash_only["numeric_screen_passed"]  # no additional risk permitted
    assert cash_only["broker_execution_allowed"] is False
