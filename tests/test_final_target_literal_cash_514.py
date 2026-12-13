"""Original final-target risk public API: no source-free CASH carry epsilon."""

import math
from copy import deepcopy

import pytest

from reflexive.research.final_target_risk import (
    FinalTargetRiskPolicy,
    assess_final_target,
)

POLICY = FinalTargetRiskPolicy(
    min_cash_weight=0.1,
    max_single_risky_weight=0.5,
    max_gross_leverage=1.0,
    max_scenario_cvar_loss=0.0,
    tail_confidence=0.95,
    max_quote_age_seconds=120,
    min_scenarios=20,
)


def query(*, cash_return=0.0, sp_return=0.0, cash_first=False, mutate_row=None):
    assets = ["CASH", "SPY"] if cash_first else ["SPY", "CASH"]
    weights = [0.9, 0.1] if cash_first else [0.1, 0.9]
    returns = [cash_return, sp_return] if cash_first else [sp_return, cash_return]
    scenarios = [returns.copy() for _ in range(20)]
    if mutate_row is not None:
        # Exactly ONE contaminated source row, not a fully corrupted panel.
        zero_cash = [0.0, sp_return] if cash_first else [sp_return, 0.0]
        scenarios = [zero_cash.copy() for _ in range(20)]
        scenarios[mutate_row] = returns.copy()
    params = {
        "assets": assets,
        "weights": weights,
        "scenarios": scenarios,
        "quotes": {"SPY": {"price": 100.0, "observed_at": "2026-11-20T10:00:00Z"}},
        "decision_asof": "2026-11-20T10:00:01Z",
        "policy": POLICY,
    }
    before = deepcopy(params)
    result = assess_final_target(**params)
    assert params == before
    assert result["broker_execution_allowed"] is False
    assert result["new_risk_authorized"] is False
    assert result["scenario_source_truth_attested"] is False
    assert result["quote_source_truth_attested"] is False
    return result


@pytest.mark.parametrize(
    "carry",
    [
        5e-324,
        -5e-324,
        1e-16,
        -1e-16,
        1e-14,
        -1e-14,
        1e-15,
        -1e-15,
    ],
)
def test_any_nonzero_cash_price_return_refused_before_cvar(carry):
    result = query(cash_return=carry)
    assert result["reason_codes"] == ["invalid_final_target_inputs"]
    assert result["numeric_screen_passed"] is False
    assert result["metrics"] == {}


@pytest.mark.parametrize("cash_first", [False, True])
def test_cash_not_last_still_cannot_fabricate_a_return(cash_first):
    result = query(cash_return=1e-16, cash_first=cash_first)
    assert result["reason_codes"] == ["invalid_final_target_inputs"]
    assert result["metrics"] == {}


def test_a_single_bad_cash_row_must_block_all_scenarios():
    result = query(cash_return=1e-16, mutate_row=19)
    assert result["reason_codes"] == ["invalid_final_target_inputs"]
    assert result["metrics"] == {}


def test_cash_carry_cannot_mask_an_actual_risky_loss_under_zero_budget():
    # A fictional +1e-14 CASH price return overwhelms a -1e-15 SPY loss.
    # Strict CVaR policy = 0.0. A tolerated cash carry falsely makes
    # the entire modeled portfolio look profitable with CVaR = 0.
    result = query(cash_return=1e-14, sp_return=-1e-15)
    assert result["reason_codes"] == ["invalid_final_target_inputs"]
    assert result["metrics"] == {}


@pytest.mark.parametrize("zero", [0.0, -0.0])
def test_literal_machine_zero_cash_stays_valid_numeric_research(zero):
    result = query(cash_return=zero)
    assert result["numeric_screen_passed"] is True
    assert result["reason_codes"] == [
        "numeric_screen_only_independent_approval_required"
    ]
    assert result["metrics"]["empirical_cvar_loss"] == 0.0


def test_non_cash_risky_return_may_have_machine_small_value():
    result = query(cash_return=0.0, sp_return=1e-14)
    assert result["numeric_screen_passed"] is True
    assert result["metrics"]["empirical_cvar_loss"] == 0.0


def test_actual_risky_loss_still_violates_zero_cvar_budget():
    result = query(cash_return=0.0, sp_return=-1e-14)
    assert "empirical_cvar_budget_breached" in result["reason_codes"]
    assert result["numeric_screen_passed"] is False


def test_ordinary_larger_cash_return_stays_invalid():
    result = query(cash_return=1e-6)
    assert result["reason_codes"] == ["invalid_final_target_inputs"]


def test_cash_zeros_reordered_dont_change_numeric_budget():
    a = query(cash_return=0.0, cash_first=False)
    b = query(cash_return=0.0, cash_first=True)
    assert a["metrics"] == b["metrics"]
    assert a["reason_codes"] == b["reason_codes"]


def test_no_nan_or_bool_coercion():
    for invalid in (math.nan, math.inf, True, "0.0"):
        result = query(cash_return=invalid)
        assert result["reason_codes"] == ["invalid_final_target_inputs"]
        assert result["metrics"] == {}
