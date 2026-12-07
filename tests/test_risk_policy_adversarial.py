"""P35 principal-quant challenger: untrusted risk policies never widen bounds."""

import pytest
from pydantic import ValidationError

from reflexive.research.independent_risk_guard import screen_new_risk
from reflexive.research.risk_policy import RiskPolicyV1


def _policy(**overrides):
    values = {
        "policy_owner": "independent-risk",
        "max_quote_age_seconds": 60,
        "max_gross_leverage": 1.5,
        "max_position_concentration": 0.4,
        "max_scenario_cvar_loss": 0.05,
        "max_order_participation": 0.05,
        "max_turnover": 0.2,
        "min_cash": 50.0,
    }
    values.update(overrides)
    return RiskPolicyV1(**values)


def _evidence():
    return {
        "reconciled": True,
        "kill_switch_clear": True,
        "calibration_eligible": True,
        "liquidity_verified": True,
        "tail_dependence_reviewed": True,
        "quote_asof": "2026-11-12T12:00:00Z",
        "gross_leverage": 1.0,
        "position_concentration": 0.3,
        "scenario_cvar_loss": 0.04,
        "order_participation": 0.01,
        "turnover": 0.1,
        "cash_after_orders": 100.0,
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("min_cash", float("inf")),
        ("min_cash", float("nan")),
        ("min_cash", "50"),
        ("max_gross_leverage", "1.5"),
        ("max_turnover", True),
        ("max_quote_age_seconds", 60.0),
        ("max_quote_age_seconds", True),
        ("broker_execution_enabled", "false"),
        ("policy_owner", "  "),
    ],
)
def test_versioned_risk_policy_refuses_coercion_and_nonfinite_limits(field, value):
    with pytest.raises(ValidationError):
        _policy(**{field: value})


def test_safe_finite_policy_has_reproducible_fingerprint_and_no_broker_authority():
    x = _policy()
    assert len(x.fingerprint()) == 64
    assert x.fingerprint() == _policy().fingerprint()
    assert x.fingerprint() != _policy(min_cash=51.0).fingerprint()
    assert x.broker_execution_enabled is False


@pytest.mark.parametrize(
    "override",
    [
        {"max_quote_age_seconds": 86401},
        {"max_quote_age_seconds": 0.5},
        {"max_gross_leverage": 100.0},
        {"max_position_concentration": 2.0},
        {"max_scenario_cvar_loss": 2.0},
        {"max_order_participation": 1.01},
        {"max_turnover": 2.01},
        {"min_cash": -100.0},
    ],
)
def test_advisory_guard_refuses_overly_permissive_policy_without_new_risk(override):
    policy = _policy().model_dump()
    policy.update(override)
    outcome = screen_new_risk(
        evidence=_evidence(), policy=policy, now="2026-11-12T12:00:30Z"
    )
    assert "independent_risk_policy_out_of_bounds" in outcome["reason_codes"]
    assert outcome["numeric_screen_passed"] is False
    assert outcome["new_risk_authorized"] is False
    assert outcome["broker_execution_allowed"] is False


def test_negative_cash_cannot_pass_even_when_caller_sets_negative_floor():
    evidence = _evidence() | {"cash_after_orders": -10.0}
    policy = _policy().model_dump() | {"min_cash": -100.0}
    checked = screen_new_risk(
        evidence=evidence, policy=policy, now="2026-11-12T12:00:30Z"
    )
    assert "cash_floor_breached" in checked["reason_codes"]
    assert "independent_risk_policy_out_of_bounds" in checked["reason_codes"]
    assert not checked["numeric_screen_passed"]
    assert checked["broker_execution_allowed"] is False


def test_numeric_risk_screen_still_passes_strict_valid_limits_without_authority():
    outcome = screen_new_risk(
        evidence=_evidence(), policy=_policy().model_dump(), now="2026-11-12T12:00:30Z"
    )
    assert outcome["numeric_screen_passed"] is True
    assert outcome["new_risk_authorized"] is False
    assert outcome["broker_execution_allowed"] is False
    assert outcome["reason_codes"] == ["independent_execution_authorization_required"]
