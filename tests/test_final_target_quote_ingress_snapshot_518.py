"""#518 pin actual plain quote dictionaries before independent CVaR work.

The hook calls the real numerical validator and only mutates the caller-owned
quote map after quote ingress. It does not replace any risk arithmetic.
"""

from __future__ import annotations

from copy import deepcopy
from math import nan

import pytest

import reflexive.research.final_target_risk as risk

POLICY = risk.FinalTargetRiskPolicy(
    min_cash_weight=0.10,
    max_single_risky_weight=0.80,
    max_gross_leverage=1.0,
    max_scenario_cvar_loss=0.10,
    tail_confidence=0.95,
    max_quote_age_seconds=60,
    min_scenarios=20,
)
FRESH = "2026-11-20T10:00:00Z"
STALE = "2026-11-19T10:00:00Z"
FUTURE = "2026-11-20T10:05:00Z"


def run(quotes: dict, *, scenarios=None):
    return risk.assess_final_target(
        assets=["SPY", "CASH"],
        weights=[0.60, 0.40],
        scenarios=scenarios if scenarios is not None else [[-0.1, 0.0]] * 40,
        quotes=quotes,
        decision_asof="2026-11-20T10:00:30Z",
        policy=POLICY,
    )


def assert_no_trading(report):
    assert report["broker_execution_allowed"] is False
    assert report["new_risk_authorized"] is False
    assert report["scenario_source_truth_attested"] is False
    assert report["quote_source_truth_attested"] is False


def later_change(monkeypatch, start: dict, replacement: dict):
    # All dictionaries at ingress are ordinary builtins. A direct Python API
    # caller can modify the same objects from another thread between checks.
    original_source = deepcopy(start)
    current = deepcopy(start)
    before = run(deepcopy(original_source))
    assert_no_trading(before)
    real_number = risk._number
    mutated = []

    def instrument_real_number(value):
        if not mutated:
            mutated.append(True)
            current["SPY"].clear()
            current["SPY"].update(replacement)
        return real_number(value)

    with monkeypatch.context() as patch:
        patch.setattr(risk, "_number", instrument_real_number)
        after = run(current)
    assert mutated == [True]
    assert current["SPY"] == replacement  # mutation definitely occurred
    assert_no_trading(after)
    return before, after


@pytest.mark.parametrize(
    "start,replacement",
    [
        ({"price": -1.0, "observed_at": FRESH}, {"price": 100.0, "observed_at": FRESH}),
        ({"price": 0.0, "observed_at": FRESH}, {"price": 100.0, "observed_at": FRESH}),
        (
            {"price": 100.0, "observed_at": STALE},
            {"price": 100.0, "observed_at": FRESH},
        ),
        (
            {"price": 100.0, "observed_at": FUTURE},
            {"price": 100.0, "observed_at": FRESH},
        ),
        ({"price": nan, "observed_at": FRESH}, {"price": 100.0, "observed_at": FRESH}),
        ({"price": 100.0, "observed_at": FRESH}, {"price": -1.0, "observed_at": STALE}),
        (
            {"price": 100.0, "observed_at": FRESH},
            {"price": 100.0, "observed_at": STALE},
        ),
        (
            {"price": 100.0, "observed_at": FRESH},
            {"price": 100.0, "observed_at": FUTURE},
        ),
        ({"price": 100.0, "observed_at": FRESH}, {}),
    ],
)
def test_late_mutation_must_not_rewrite_original_quote_admission(
    monkeypatch,
    start,
    replacement,
):
    before, after = later_change(monkeypatch, {"SPY": start}, replacement)
    assert after == before


def test_source_before_call_may_legitimately_change_result():
    stale = run({"SPY": {"price": 100.0, "observed_at": STALE}})
    fresh = run({"SPY": {"price": 100.0, "observed_at": FRESH}})
    assert stale["numeric_screen_passed"] is False
    assert "stale_or_future_quote" in stale["reason_codes"]
    assert fresh["numeric_screen_passed"] is True
    assert_no_trading(stale)
    assert_no_trading(fresh)


def test_normal_input_not_mutated_by_screen():
    quotes = {"SPY": {"price": 100.0, "observed_at": FRESH}}
    original = deepcopy(quotes)
    good = run(quotes)
    assert quotes == original
    assert good["numeric_screen_passed"] is True
    assert_no_trading(good)


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        0,
        [],
        "100",
        {"price": 1.0},
        {"price": 100, "observed_at": FRESH, "other": True},
    ],
)
def test_invalid_nested_structure_still_returns_fail_closed(invalid):
    report = run({"SPY": invalid})
    assert "invalid_or_missing_quote" in report["reason_codes"]
    assert report["numeric_screen_passed"] is False
    assert_no_trading(report)


def test_real_scenario_loss_keeps_real_cvar_after_snapshot():
    result = run(
        {"SPY": {"price": 100.0, "observed_at": FRESH}}, scenarios=[[-0.10, 0.0]] * 40
    )
    assert result["metrics"]["empirical_cvar_loss"] == pytest.approx(0.06)
    assert result["numeric_screen_passed"] is True
    assert_no_trading(result)


def later_rebind(monkeypatch, start: dict, replacement: dict):
    original = deepcopy(start)
    caller = deepcopy(start)
    expected = run(deepcopy(original))
    real_number = risk._number
    changed = []

    def instrument_real_number(value):
        if not changed:
            changed.append(True)
            caller.clear()
            caller.update(deepcopy(replacement))
        return real_number(value)

    with monkeypatch.context() as patch:
        patch.setattr(risk, "_number", instrument_real_number)
        actual = run(caller)
    assert changed == [True]
    assert caller == replacement
    assert_no_trading(actual)
    return expected, actual


@pytest.mark.parametrize(
    "start,replacement",
    [
        ({"SPY": {"price": 100.0, "observed_at": STALE}}, {}),
        ({"SPY": {"price": -1.0, "observed_at": FRESH}}, {}),
        (
            {"SPY": {"price": 100.0, "observed_at": STALE}},
            {"SPY": {"price": 100.0, "observed_at": FRESH}},
        ),
        (
            {"SPY": {"price": 100.0, "observed_at": FRESH}},
            {"SPY": {"price": 100.0, "observed_at": STALE}},
        ),
        (
            {"SPY": {"price": 100.0, "observed_at": FRESH}},
            {"SPY": {"price": -1.0, "observed_at": STALE}},
        ),
    ],
)
def test_late_external_quote_map_rebinding_does_not_change_screen(
    monkeypatch,
    start,
    replacement,
):
    expected, actual = later_rebind(monkeypatch, start, replacement)
    assert actual == expected


def test_quote_snapshot_stays_independent_of_other_asset_price_scenarios():
    scenarios = [[-0.02, 0.0] for _ in range(40)]
    report = run({"SPY": {"price": 100.0, "observed_at": FRESH}}, scenarios=scenarios)
    assert report["metrics"]["empirical_cvar_loss"] == pytest.approx(0.012)
    assert report["numeric_screen_passed"] is True
    assert_no_trading(report)


@pytest.mark.parametrize(
    "start,replacement",
    [
        ({"price": 100.0}, {"price": 100.0, "observed_at": FRESH}),
        (
            {"price": 100.0, "observed_at": FRESH, "extra": 1},
            {"price": 100.0, "observed_at": FRESH},
        ),
    ],
)
def test_late_implicit_source_schema_repair_must_not_make_quote_valid(
    monkeypatch,
    start,
    replacement,
):
    before, after = later_change(monkeypatch, {"SPY": start}, replacement)
    assert after == before
    assert after["reason_codes"] == ["invalid_or_missing_quote"]


def test_late_parent_quote_map_replacement_cannot_hide_unexpected_symbol(monkeypatch):
    start = {"SPY": {"price": 100.0, "observed_at": FRESH}}
    replacement = {"QQQ": {"price": -1.0, "observed_at": STALE}}
    expected, observed = later_rebind(monkeypatch, start, replacement)
    assert observed == expected
    assert observed["numeric_screen_passed"] is True
