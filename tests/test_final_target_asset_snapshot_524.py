"""#524 pin source asset order and CASH identity before independent scenario math."""

from copy import deepcopy

import pytest

import reflexive.research.final_target_risk as risk

POLICY = risk.FinalTargetRiskPolicy(
    min_cash_weight=0.10,
    max_single_risky_weight=0.99,
    max_gross_leverage=1.0,
    max_scenario_cvar_loss=0.10,
    tail_confidence=0.95,
    max_quote_age_seconds=60,
    min_scenarios=20,
)


def screen(assets, *, weights=None):
    return risk.assess_final_target(
        assets=assets,
        weights=[0.60, 0.40] if weights is None else weights,
        scenarios=[[0.0, 0.0]] * 40,
        quotes={"SPY": {"price": 100.0, "observed_at": "2026-11-20T10:00:00Z"}},
        decision_asof="2026-11-20T10:00:30Z",
        policy=POLICY,
    )


def assert_flags(report):
    for field in (
        "broker_execution_allowed",
        "new_risk_authorized",
        "quote_source_truth_attested",
        "scenario_source_truth_attested",
    ):
        assert report[field] is False


def after_asset_change(monkeypatch, replacement, *, weights=None):
    pristine = ["SPY", "CASH"]
    caller = deepcopy(pristine)
    original = screen(pristine, weights=weights)
    real_number = risk._number
    hits = []

    def mutate_then_calculate(x):
        if not hits:
            hits.append(True)
            caller[:] = list(replacement)
        return real_number(x)

    with monkeypatch.context() as p:
        p.setattr(risk, "_number", mutate_then_calculate)
        changed = screen(caller, weights=weights)
    assert hits == [True]
    assert caller == replacement
    assert_flags(original)
    assert_flags(changed)
    return original, changed


@pytest.mark.parametrize(
    "replacement",
    [
        ["CASH", "SPY"],
        ["SPY", "QQQ"],
        ["SPY"],
        [],
        ["SPY", "CASH", "QQQ"],
        ["QQQ", "CASH"],
    ],
)
def test_late_caller_asset_reorder_or_removal_does_not_rewrite_risk(
    monkeypatch,
    replacement,
):
    original, changed = after_asset_change(monkeypatch, replacement)
    assert changed == original
    assert original["numeric_screen_passed"] is True
    assert original["metrics"]["cash_weight"] == 0.4


def test_late_asset_swap_cannot_make_below_min_cash_appear_funded(monkeypatch):
    baseline, changed = after_asset_change(
        monkeypatch, ["CASH", "SPY"], weights=[0.95, 0.05]
    )
    assert "cash_floor_breached" in baseline["reason_codes"]
    assert baseline["numeric_screen_passed"] is False
    assert changed == baseline


def test_genuine_pre_entry_asset_reassignment_is_rejected():
    report = screen(["SPY", "QQQ"])
    assert report["numeric_screen_passed"] is False
    assert report["reason_codes"] == ["invalid_final_target_inputs"]
    assert_flags(report)


def test_valid_asset_source_is_never_mutated():
    source = ["SPY", "CASH"]
    before = source.copy()
    report = screen(source)
    assert source == before
    assert report["numeric_screen_passed"] is True
    assert_flags(report)


def test_legitimate_source_order_change_before_ingress_is_observed():
    report = screen(["CASH", "SPY"])
    assert report["numeric_screen_passed"] is True
    assert report["metrics"]["cash_weight"] == 0.6
    assert report["metrics"]["max_risky_weight"] == 0.4
    assert_flags(report)


def test_strict_original_budget_is_unaffected():
    report = screen(["SPY", "CASH"], weights=[0.6, 0.4])
    assert report["numeric_screen_passed"] is True
    assert report["metrics"]["gross_leverage"] == 1.0
    assert report["metrics"]["max_risky_weight"] == 0.6
    assert_flags(report)
