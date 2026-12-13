"""#468 bounded final-target scenario x asset computational budget."""

from __future__ import annotations

from copy import deepcopy

import pytest

from reflexive.research.final_target_risk import (
    FinalTargetRiskPolicy,
    assess_final_target,
)


def _policy():
    return FinalTargetRiskPolicy(
        min_cash_weight=0.10,
        max_single_risky_weight=0.80,
        max_gross_leverage=1.0,
        max_scenario_cvar_loss=0.10,
        tail_confidence=0.95,
        max_quote_age_seconds=60,
        min_scenarios=20,
    )


def _panel(n_assets, n_scenarios, *, unusual_row=None):
    assets = [f"RISK{i:04}" for i in range(n_assets - 1)] + ["CASH"]
    weights = [0.0] * (n_assets - 1) + [1.0]
    row = [0.0] * n_assets if unusual_row is None else unusual_row
    scenarios = [row] * n_scenarios
    quotes = {
        name: {"price": 100.0, "observed_at": "2026-11-19T12:00:00Z"}
        for name in assets[:-1]
    }
    return {
        "assets": assets,
        "weights": weights,
        "scenarios": scenarios,
        "quotes": quotes,
        "decision_asof": "2026-11-19T12:00:30Z",
        "policy": _policy(),
    }


def _run(data):
    result = assess_final_target(**data)
    assert result["broker_execution_allowed"] is False
    assert result["new_risk_authorized"] is False
    assert result["scenario_source_truth_attested"] is False
    assert result["quote_source_truth_attested"] is False
    return result


@pytest.mark.parametrize(
    "n_assets,n_scenarios",
    [
        (257, 20),  # across the independent instrument bound
        (101, 10000),  # 1,010,000 input matrix cells
        (256, 3907),  # 1,000,192 input matrix cells
    ],
)
def test_oversized_risk_panel_fails_closed_with_stable_reason(n_assets, n_scenarios):
    data = _panel(n_assets, n_scenarios)
    report = _run(data)
    assert report["numeric_screen_passed"] is False
    assert report["reason_codes"] == ["risk_panel_capacity_exceeded"]
    assert report["metrics"] == {}


@pytest.mark.parametrize(
    "n_assets,n_scenarios",
    [
        (256, 20),  # 256 instrument bound inclusive
        (100, 10000),  # exactly one million matrix cells
        (256, 3906),  # largest complete 256-column panel under a million
    ],
)
def test_documented_capacity_boundaries_allow_valid_cash_only_numeric_screen(
    n_assets, n_scenarios
):
    data = _panel(n_assets, n_scenarios)
    report = _run(data)
    assert report["numeric_screen_passed"] is True
    assert report["metrics"]["n_scenarios"] == n_scenarios
    assert report["metrics"]["empirical_cvar_loss"] == 0.0
    assert report["reason_codes"] == [
        "numeric_screen_only_independent_approval_required"
    ]


def test_invalid_large_row_is_not_scanned_before_denying_excessive_panel():
    # Intentionally malformed scenario evidence: admission budget should
    # refuse before traversing rows or creating numeric covariance products.
    data = _panel(101, 10000, unusual_row=object())
    report = _run(data)
    assert report["reason_codes"] == ["risk_panel_capacity_exceeded"]


def test_panel_rejection_preserves_inputs_and_unchanged_good_small_policy():
    data = _panel(257, 20)
    original = deepcopy(data)
    report = _run(data)
    assert data == original
    assert report["numeric_screen_passed"] is False
    small = _panel(2, 20)
    assert _run(small)["numeric_screen_passed"] is True


def test_policy_invalid_and_oversized_panel_are_both_reported_fail_closed():
    data = _panel(257, 20)
    data["policy"] = _policy().model_copy(
        update={"max_scenario_cvar_loss": float("inf")}
    )
    result = _run(data)
    assert "risk_panel_capacity_exceeded" in result["reason_codes"]
    assert "invalid_final_target_policy" in result["reason_codes"]
    assert result["numeric_screen_passed"] is False
