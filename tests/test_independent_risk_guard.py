"""Adversarial independent risk screen fixtures."""

import pytest

from reflexive.research.independent_risk_guard import screen_new_risk

E = {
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
P = {
    "max_quote_age_seconds": 60,
    "max_gross_leverage": 1.5,
    "max_position_concentration": 0.4,
    "max_scenario_cvar_loss": 0.05,
    "max_order_participation": 0.05,
    "max_turnover": 0.2,
    "min_cash": 50.0,
}


def screen(e=None, p=None):
    return screen_new_risk(
        evidence=E if e is None else e,
        policy=P if p is None else p,
        now="2026-11-12T12:00:30Z",
    )


def test_clean_screen_does_not_authorize_execution():
    result = screen()
    assert result["numeric_screen_passed"]
    assert not result["new_risk_authorized"]
    assert not result["broker_execution_allowed"]


@pytest.mark.parametrize(
    "field,value,reason",
    [
        (
            "gross_leverage",
            float("nan"),
            "missing_or_invalid_independent_risk_evidence",
        ),
        ("scenario_cvar_loss", 0.06, "scenario_cvar_loss_limit_breached"),
        ("quote_asof", "2026-11-11T12:00:00Z", "stale_or_future_quote"),
        ("reconciled", False, "unreconciled_orders_or_positions"),
        ("kill_switch_clear", False, "operator_halt_or_unknown"),
        ("liquidity_verified", False, "liquidity_not_verified"),
        ("cash_after_orders", 0.0, "cash_floor_breached"),
        ("order_participation", 0.9, "order_participation_limit_breached"),
    ],
)
def test_adversarial_blocks(field, value, reason):
    result = screen(E | {field: value})
    assert reason in result["reason_codes"]
    assert not result["numeric_screen_passed"]
    assert not result["new_risk_authorized"]


def test_missing_policy_fails_closed():
    result = screen(p={})
    assert "missing_or_invalid_independent_risk_evidence" in result["reason_codes"]


@pytest.mark.parametrize(
    "override",
    [
        {"quote_asof": "2026-11-12T12:01:00Z"},
        {"quote_asof": "2026-11-12T12:00:00"},
        {"gross_leverage": float("inf")},
        {"position_concentration": float("nan")},
        {"cash_after_orders": -0.01},
        {"calibration_eligible": "true"},
        {"kill_switch_clear": None},
    ],
)
def test_adversarial_wrong_timestamp_nonfinite_and_forged_evidence_blocked(override):
    result = screen(E | override)
    assert not result["numeric_screen_passed"]
    assert result["broker_execution_allowed"] is False
    assert result["new_risk_authorized"] is False
