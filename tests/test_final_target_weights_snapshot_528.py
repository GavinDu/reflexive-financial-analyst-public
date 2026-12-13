"""#528: Pin caller-owned portfolio weights before validating source risk.

The interception wraps the real _time parser and only mutates external inputs;
original portfolio risk, observed timestamps and CVaR all run unmocked.
"""

from __future__ import annotations

import math
from copy import deepcopy

import pytest

import reflexive.research.final_target_risk as risk

POLICY = risk.FinalTargetRiskPolicy(
    min_cash_weight=0.10,
    max_single_risky_weight=0.99,
    max_gross_leverage=1.0,
    max_scenario_cvar_loss=0.06,
    tail_confidence=0.95,
    max_quote_age_seconds=60,
    min_scenarios=20,
)


def assess(weights):
    report = risk.assess_final_target(
        assets=["SPY", "CASH"],
        weights=weights,
        scenarios=[[-0.10, 0.0] for _ in range(40)],
        quotes={"SPY": {"price": 100.0, "observed_at": "2026-11-20T10:00:00Z"}},
        decision_asof="2026-11-20T10:00:30Z",
        policy=POLICY,
    )
    for key in (
        "broker_execution_allowed",
        "new_risk_authorized",
        "quote_source_truth_attested",
        "scenario_source_truth_attested",
    ):
        assert report[key] is False
    return report


def late_change(monkeypatch, initial, replacement):
    baseline = assess(deepcopy(initial))
    caller = deepcopy(initial)
    original_time = risk._time
    changes = []

    def mutate_then_parse_real_time(value):
        if not changes:
            changes.append(True)
            caller[:] = deepcopy(replacement)
        return original_time(value)

    with monkeypatch.context() as patch:
        patch.setattr(risk, "_time", mutate_then_parse_real_time)
        actual = assess(caller)
    assert changes == [True]
    assert caller == replacement
    return baseline, actual


@pytest.mark.parametrize(
    "starting,later",
    [
        ([0.95, 0.05], [0.5, 0.5]),
        ([0.5, 0.5], [0.95, 0.05]),
        ([0.8, 0.2], [0.5, 0.5]),
        ([0.4, 0.6], [0.8, 0.2]),
        ([0.5, 0.5], []),
        ([0.5, 0.5], [1.0]),
        ([0.5, 0.5], [0.3, 0.3, 0.4]),
        ([0.5, 0.5], [0.5, -0.5]),
    ],
)
def test_late_caller_weights_must_not_rewrite_original_risk(
    monkeypatch, starting, later
):
    original, after = late_change(monkeypatch, starting, later)
    assert after == original


def test_cannot_mint_cash_or_erase_cvar_by_late_weights_change(monkeypatch):
    original, after = late_change(monkeypatch, [0.95, 0.05], [0.5, 0.5])
    assert after == original
    assert "cash_floor_breached" in original["reason_codes"]
    assert "empirical_cvar_budget_breached" in original["reason_codes"]
    assert original["metrics"]["cash_weight"] == 0.05
    assert original["metrics"]["empirical_cvar_loss"] == pytest.approx(0.095)


def test_real_pre_ingress_weight_change_is_visible():
    bad = assess([0.95, 0.05])
    good = assess([0.5, 0.5])
    assert bad["numeric_screen_passed"] is False
    assert good["numeric_screen_passed"] is True
    assert (
        bad["metrics"]["empirical_cvar_loss"] > good["metrics"]["empirical_cvar_loss"]
    )


def test_source_list_unchanged_after_screen():
    original = [0.5, 0.5]
    before = original.copy()
    result = assess(original)
    assert original == before
    assert result["numeric_screen_passed"] is True


class FakeWeightList(list):
    def __iter__(self):
        return iter([0.5, 0.5])


class ExplodingWeightList(list):
    def __iter__(self):
        raise AssertionError("untrusted weight list iter must not execute")


class FakeLengthWeights(list):
    def __len__(self):
        return 2


@pytest.mark.parametrize(
    "bad",
    [
        FakeWeightList([0.95, 0.05]),
        ExplodingWeightList([0.95, 0.05]),
        FakeLengthWeights([1.0]),
    ],
)
def test_custom_list_methods_cannot_forge_funding_or_throw(bad):
    result = assess(bad)
    assert result["numeric_screen_passed"] is False
    assert result["reason_codes"] == ["invalid_final_target_inputs"]
    assert result["metrics"] == {}


@pytest.mark.parametrize("bad", [[], [0.5], [0.3, 0.3, 0.4], None, "0.5,0.5"])
def test_malformed_weight_inventory_remains_fail_closed(bad):
    result = assess(bad)
    assert result["numeric_screen_passed"] is False
    assert result["reason_codes"] == ["invalid_final_target_inputs"]
    assert result["metrics"] == {}


def test_nonfinite_and_boolean_weights_remain_invalid():
    for bad in ([math.nan, 0.5], [0.5, math.inf], [True, 0.5], ["0.5", 0.5]):
        result = assess(bad)
        assert result["numeric_screen_passed"] is False
        assert result["reason_codes"] == ["invalid_final_target_inputs"]
        assert result["metrics"] == {}
