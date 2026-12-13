"""#526: source-snapshot scenario rows before independently computed CVaR.

The adversarial hook calls the real public risk function and the real _number.
It only mutates externally owned scenarios after the screen has begun.
"""

from __future__ import annotations

import math
from copy import deepcopy

import pytest

import reflexive.research.final_target_risk as risk

POLICY = risk.FinalTargetRiskPolicy(
    min_cash_weight=0.10,
    max_single_risky_weight=0.90,
    max_gross_leverage=1.0,
    max_scenario_cvar_loss=0.01,
    tail_confidence=0.95,
    max_quote_age_seconds=60,
    min_scenarios=20,
)


def panel(spy: float = -0.10) -> list[list[float]]:
    return [[spy, 0.0] for _ in range(40)]


def assess(scenarios) -> dict:
    result = risk.assess_final_target(
        assets=["SPY", "CASH"],
        weights=[0.5, 0.5],
        scenarios=scenarios,
        quotes={"SPY": {"price": 100.0, "observed_at": "2026-11-20T10:00:00Z"}},
        decision_asof="2026-11-20T10:00:30Z",
        policy=POLICY,
    )
    assert result["broker_execution_allowed"] is False
    assert result["new_risk_authorized"] is False
    assert result["scenario_source_truth_attested"] is False
    assert result["quote_source_truth_attested"] is False
    return result


def late_change(monkeypatch, initial, mutation):
    baseline = assess(deepcopy(initial))
    owned = deepcopy(initial)
    original_number = risk._number
    calls = []

    def mutate_then_call_real_number(x):
        if not calls:
            calls.append(True)
            mutation(owned)
        return original_number(x)

    with monkeypatch.context() as patch:
        patch.setattr(risk, "_number", mutate_then_call_real_number)
        replay = assess(owned)
    assert calls == [True]
    return baseline, replay


def replace_all(new):
    def change(owned):
        owned[:] = deepcopy(new)

    return change


@pytest.mark.parametrize(
    "before,after",
    [
        (-0.1, 0.02),
        (0.02, -0.1),
        (-0.1, 0.0),
        (0.0, -0.1),
    ],
)
def test_late_outer_rebinding_cannot_rewrite_real_cvar(monkeypatch, before, after):
    baseline, replay = late_change(
        monkeypatch, panel(before), replace_all(panel(after))
    )
    assert replay == baseline


@pytest.mark.parametrize("to", [[], panel(0.01)[:19], panel(0.01) + panel(0.01)])
def test_late_deletion_or_extra_scenarios_do_not_change_admitted_sample(
    monkeypatch, to
):
    baseline, replay = late_change(monkeypatch, panel(-0.1), replace_all(to))
    assert replay == baseline
    assert baseline["metrics"]["n_scenarios"] == 40


@pytest.mark.parametrize("replacement", [-0.1, 0.0, 0.01, -0.01])
def test_late_inner_source_cell_mutation_does_not_change_first_known_loss(
    monkeypatch, replacement
):
    initial = panel(0.02)

    def mutation(source):
        for row in source:
            row[0] = replacement

    baseline, replay = late_change(monkeypatch, initial, mutation)
    assert replay == baseline
    assert baseline["numeric_screen_passed"] is True


def test_late_repair_of_nonfinite_original_scenario_cannot_pass(monkeypatch):
    source = panel(0.02)
    source[39][0] = math.nan
    baseline, replay = late_change(monkeypatch, source, replace_all(panel(0.02)))
    assert replay == baseline
    assert baseline["reason_codes"] == ["invalid_final_target_inputs"]
    assert baseline["metrics"] == {}


def test_late_repair_of_missing_cash_return_cannot_pass(monkeypatch):
    source = panel(0.02)
    source[39] = [0.02, 0.01]
    baseline, replay = late_change(monkeypatch, source, replace_all(panel(0.02)))
    assert replay == baseline
    assert baseline["reason_codes"] == ["invalid_final_target_inputs"]


def test_real_pre_ingress_scenario_change_still_changes_tail_risk():
    bad = assess(panel(-0.1))
    good = assess(panel(0.02))
    assert "empirical_cvar_budget_breached" in bad["reason_codes"]
    assert good["numeric_screen_passed"] is True
    assert bad["metrics"]["empirical_cvar_loss"] == pytest.approx(0.05)
    assert good["metrics"]["empirical_cvar_loss"] == 0.0


def test_original_scenario_input_remains_unmodified():
    source = panel(-0.1)
    original = deepcopy(source)
    report = assess(source)
    assert source == original
    assert "empirical_cvar_budget_breached" in report["reason_codes"]


class FakePanel(list):
    def __iter__(self):
        return iter(panel(0.02))


class BombPanel(list):
    def __iter__(self):
        raise AssertionError("untrusted scenario-list iterator must never execute")


class FakeRow(list):
    def __iter__(self):
        return iter([0.02, 0.0])


class BombRow(list):
    def __iter__(self):
        raise AssertionError("untrusted source-row iterator must never execute")


@pytest.mark.parametrize("untrusted", [FakePanel(panel(-0.1)), BombPanel(panel(-0.1))])
def test_scenario_list_subclass_cannot_forge_or_crash_risk(untrusted):
    report = assess(untrusted)
    assert report["numeric_screen_passed"] is False
    assert report["reason_codes"] == ["invalid_final_target_inputs"]
    assert report["metrics"] == {}


@pytest.mark.parametrize("row", [FakeRow([-0.1, 0.0]), BombRow([-0.1, 0.0])])
def test_scenario_row_subclass_cannot_fake_arithmetic_or_crash(row):
    scenarios = panel(-0.1)
    scenarios[0] = row
    report = assess(scenarios)
    assert report["numeric_screen_passed"] is False
    assert report["reason_codes"] == ["invalid_final_target_inputs"]
    assert report["metrics"] == {}


def test_canonical_scenario_return_domain_unchanged_for_valid_records():
    good = assess(panel(-0.01))
    assert good["numeric_screen_passed"] is True
    assert good["metrics"]["empirical_cvar_loss"] == pytest.approx(0.005)
    assert assess(panel(-0.1))["numeric_screen_passed"] is False


def test_scenario_record_over_10000_fails_with_original_input_reason():
    result = assess([[0.0, 0.0]] * 10001)
    assert result["reason_codes"] == ["invalid_final_target_inputs"]
    assert result["metrics"] == {}


def test_ragged_very_long_single_row_fails_before_cell_coercion():
    class NoCoercion:
        def __float__(self):
            raise AssertionError("no conversion of oversized invalid row")

    source = panel(0.02)
    source[0] = [NoCoercion()] * 1000
    result = assess(source)
    assert result["reason_codes"] == ["invalid_final_target_inputs"]
    assert result["metrics"] == {}
