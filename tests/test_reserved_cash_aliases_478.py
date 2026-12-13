"""#478 prevent reserved base-CASH from being forged as a risky asset alias."""

from __future__ import annotations

from copy import deepcopy

import pytest

from reflexive.research.final_target_risk import (
    FinalTargetRiskPolicy,
    assess_final_target,
)


def _screen(name: str) -> dict:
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
        "assets": [name, "CASH"],
        "weights": [0.25, 0.75],
        "scenarios": [[0.0, 0.0] for _ in range(40)],
        "quotes": {name: {"price": 1.0, "observed_at": "2026-11-19T12:00:00Z"}},
        "decision_asof": "2026-11-19T12:00:30Z",
        "policy": policy,
    }
    before = deepcopy(inputs)
    report = assess_final_target(**inputs)
    assert inputs == before
    for key in (
        "broker_execution_allowed",
        "new_risk_authorized",
        "scenario_source_truth_attested",
        "quote_source_truth_attested",
    ):
        assert report[key] is False
    return report


@pytest.mark.parametrize(
    "forged",
    [
        "cash",
        "Cash",
        "CaSh",
        "cash ",
        " CASH ",
        "\tCaSh\n",
        "ＣＡＳＨ",
        "ｃａｓｈ",
        "𝖢𝖠𝖲𝖧",
        "𝙲𝙰𝚂𝙷",
    ],
)
def test_base_currency_cannot_be_reintroduced_as_tradable_alias(forged):
    report = _screen(forged)
    assert report["numeric_screen_passed"] is False
    assert report["reason_codes"] == ["invalid_final_target_inputs"]
    assert report["metrics"] == {}


@pytest.mark.parametrize(
    "distinct_instrument",
    [
        "SPY",
        "CASH.ETF",
        "NYSE:CASH",
        "X-CASH",
        "CASHFLOW",
    ],
)
def test_distinct_qualified_or_non_cash_ticker_still_evaluates(distinct_instrument):
    report = _screen(distinct_instrument)
    assert report["numeric_screen_passed"] is True
    assert report["reason_codes"] == [
        "numeric_screen_only_independent_approval_required"
    ]


def test_cash_itself_remains_required_and_is_not_a_quote_source():
    report = _screen("CASH")
    assert report["numeric_screen_passed"] is False
    assert report["reason_codes"] == ["invalid_final_target_inputs"]
