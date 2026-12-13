"""#476 final target must be fully funded without implicit 1e-9 shortfall."""

from __future__ import annotations

from copy import deepcopy
from math import fsum, nextafter

import pytest

from reflexive.research.final_target_risk import (
    FinalTargetRiskPolicy,
    assess_final_target,
)


def evaluate(weights: list[float]) -> dict:
    assets = [f"SEC{i}" for i in range(len(weights) - 1)] + ["CASH"]
    policy = FinalTargetRiskPolicy(
        min_cash_weight=0.0,
        max_single_risky_weight=1.0,
        max_gross_leverage=1.0,
        max_scenario_cvar_loss=1.0,
        tail_confidence=0.95,
        max_quote_age_seconds=60,
        min_scenarios=20,
    )
    data = {
        "assets": assets,
        "weights": weights,
        "scenarios": [[0.0] * len(assets) for _ in range(40)],
        "quotes": {
            a: {"price": 100.0, "observed_at": "2026-11-19T12:00:00Z"}
            for a in assets
            if a != "CASH"
        },
        "decision_asof": "2026-11-19T12:00:30Z",
        "policy": policy,
    }
    before = deepcopy(data)
    outcome = assess_final_target(**data)
    assert data == before
    for field in (
        "broker_execution_allowed",
        "new_risk_authorized",
        "quote_source_truth_attested",
        "scenario_source_truth_attested",
    ):
        assert outcome[field] is False
    return outcome


@pytest.mark.parametrize(
    "weights",
    [
        [0.6, 0.3999999995],
        [0.6, 0.39999999999],
        [0.0, nextafter(1.0, 0.0)],
        [nextafter(1.0, 0.0), 0.0],
        [0.1, 0.2, 0.6999999999],
        [0.2, 0.2, 0.2, 0.3999999995],
    ],
)
def test_positive_source_weight_shortfall_is_not_minted_as_funding(weights):
    assert fsum(weights) < 1.0
    result = evaluate(weights)
    assert result["numeric_screen_passed"] is False
    assert "weights_not_fully_funded" in result["reason_codes"]


@pytest.mark.parametrize(
    "weights",
    [
        [0.6, 0.40000000005],
        [0.5, nextafter(nextafter(0.5, 1.0), 1.0)],
    ],
)
def test_small_source_overfunding_reports_funding_violation_as_well_as_gross(weights):
    assert fsum(weights) > 1.0
    result = evaluate(weights)
    assert result["numeric_screen_passed"] is False
    assert "weights_not_fully_funded" in result["reason_codes"]
    assert "gross_leverage_limit_breached" in result["reason_codes"]


@pytest.mark.parametrize(
    "weights",
    [
        [0.5, 0.5],
        [0.1, 0.2, 0.7],
        [0.3, 0.3, 0.4],
        [0.6, nextafter(0.4, 0.0)],
        [0.0, 1.0],
    ],
)
def test_exact_float_fsum_equivalence_does_not_reject_common_decimals(weights):
    assert fsum(weights) == 1.0
    result = evaluate(weights)
    assert result["numeric_screen_passed"] is True
    assert result["reason_codes"] == [
        "numeric_screen_only_independent_approval_required"
    ]


def test_source_total_does_not_establish_independently_verified_custody():
    result = evaluate([0.1, 0.2, 0.7])
    assert result["metrics"]["gross_leverage"] == 1.0
    assert result["new_risk_authorized"] is False
    assert result["broker_execution_allowed"] is False
