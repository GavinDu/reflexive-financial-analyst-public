"""#474 machine-reported CVaR must exactly match independent scenario risk.

A formatted display approximation is not an authoritative source claim.
Every return is nonauthorizing even when the machine metric matches.
"""

from __future__ import annotations

from copy import deepcopy
from math import nextafter

import pytest

from reflexive.research.final_target_risk import (
    FinalTargetRiskPolicy,
    assess_final_target,
)

MIN_POSITIVE_FLOAT = float.fromhex("0x0.0000000000001p-1022")


def _screen(loss: float, reported: object = None) -> dict:
    policy = FinalTargetRiskPolicy(
        min_cash_weight=0.0,
        max_single_risky_weight=1.0,
        max_gross_leverage=1.0,
        max_scenario_cvar_loss=1.0,
        tail_confidence=0.95,
        max_quote_age_seconds=60,
        min_scenarios=20,
    )
    inputs = {
        "assets": ["SPY", "CASH"],
        "weights": [1.0, 0.0],
        "scenarios": [[-loss, 0.0] for _ in range(40)],
        "quotes": {"SPY": {"price": 100.0, "observed_at": "2026-11-19T12:00:00Z"}},
        "decision_asof": "2026-11-19T12:00:30Z",
        "policy": policy,
        "reported_cvar_loss": reported,
    }
    before = deepcopy(inputs)
    result = assess_final_target(**inputs)
    assert inputs == before
    for field in (
        "new_risk_authorized",
        "broker_execution_allowed",
        "scenario_source_truth_attested",
        "quote_source_truth_attested",
    ):
        assert result[field] is False
    return result


@pytest.mark.parametrize(
    "measured,forged",
    [
        (MIN_POSITIVE_FLOAT, 0.0),
        (1e-300, 0.0),
        (1e-13, 0.0),
        (5e-10, 0.0),
        (0.125, nextafter(0.125, 1.0)),
        (0.125, nextafter(0.125, 0.0)),
        (0.125, 0.125000001),
    ],
)
def test_no_absolute_epsilon_masks_mismatched_machine_evidence(measured, forged):
    report = _screen(measured, forged)
    assert report["metrics"]["empirical_cvar_loss"] == measured
    assert report["numeric_screen_passed"] is False
    assert report["reason_codes"] == ["reported_cvar_mismatch"]


@pytest.mark.parametrize(
    "loss",
    [
        0.0,
        MIN_POSITIVE_FLOAT,
        1e-300,
        1e-13,
        5e-10,
        0.125,
    ],
)
def test_machine_report_equal_to_independent_risk_is_valid_numeric_evidence(loss):
    report = _screen(loss, loss)
    assert report["numeric_screen_passed"] is True
    assert report["metrics"]["empirical_cvar_loss"] == loss
    assert report["reason_codes"] == [
        "numeric_screen_only_independent_approval_required"
    ]


def test_none_claim_stays_optional_but_does_not_authorize_orders():
    report = _screen(0.125, None)
    assert report["numeric_screen_passed"] is True
    assert report["new_risk_authorized"] is False
    assert report["broker_execution_allowed"] is False


def test_malformed_reported_claim_cannot_bypass_direct_risk_check():
    for forged in ("0", True, -0.1, float("nan"), float("inf")):
        report = _screen(0.125, forged)
        assert report["numeric_screen_passed"] is False
        assert report["reason_codes"] == ["reported_cvar_mismatch"]
