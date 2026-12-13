"""#480: an ambiguous duplicate ticker may not split concentration exposure.

No implicit exchange mapping: this is an arithmetic research-only reject rule.
"""

from copy import deepcopy

import pytest

from reflexive.research.final_target_risk import (
    FinalTargetRiskPolicy,
    assess_final_target,
)


def evaluate(assets: list[str], weights: list[float]) -> dict:
    pol = FinalTargetRiskPolicy(
        min_cash_weight=0.1,
        max_single_risky_weight=0.5,
        max_gross_leverage=1.0,
        max_scenario_cvar_loss=0.10,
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
        "policy": pol,
    }
    old = deepcopy(data)
    result = assess_final_target(**data)
    assert data == old
    assert result["new_risk_authorized"] is False
    assert result["broker_execution_allowed"] is False
    assert result["quote_source_truth_attested"] is False
    assert result["scenario_source_truth_attested"] is False
    return result


@pytest.mark.parametrize(
    "duplicate",
    [
        "spy",
        "Spy",
        "ＳＰＹ",
        "Ｓｐｙ",
        "𝖲𝖯𝖸",
        "SPY ",
        " SPY",
        "SPY\t",
        "KQQ",  # last is paired separately
    ],
)
def test_ambiguous_unqualified_symbol_aliases_block_duplicated_exposure(duplicate):
    base = "KQQ" if duplicate == "KQQ" else "SPY"
    result = evaluate([base, duplicate, "CASH"], [0.4, 0.4, 0.2])
    assert result["numeric_screen_passed"] is False
    assert result["reason_codes"] == ["invalid_final_target_inputs"]
    assert result["metrics"] == {}


def test_three_distinct_risky_names_do_not_collapse():
    report = evaluate(["SPY", "QQQ", "GLD", "CASH"], [0.3, 0.2, 0.2, 0.3])
    assert report["numeric_screen_passed"] is True


def test_explicit_venue_qualification_remains_distinct_by_identity():
    report = evaluate(["NYSE:SPY", "NASDAQ:SPY", "CASH"], [0.4, 0.4, 0.2])
    assert report["numeric_screen_passed"] is True


def test_broker_and_risk_never_authorized_even_on_valid_alias_free_universe():
    report = evaluate(["SPY", "QQQ", "CASH"], [0.4, 0.4, 0.2])
    assert report["numeric_screen_passed"] is True
    assert report["new_risk_authorized"] is False
    assert report["broker_execution_allowed"] is False


def test_duplicate_exact_symbol_remains_blocked():
    report = evaluate(["SPY", "SPY", "CASH"], [0.4, 0.4, 0.2])
    assert report["numeric_screen_passed"] is False
    assert "invalid_final_target_inputs" in report["reason_codes"]


def test_same_qualified_venue_symbol_spelled_in_different_case_is_ambiguous():
    result = evaluate(["NYSE:SPY", "nyse:spy", "CASH"], [0.4, 0.4, 0.2])
    assert result["numeric_screen_passed"] is False
    assert result["reason_codes"] == ["invalid_final_target_inputs"]


def test_compatibility_normalization_does_not_erase_distinct_qualified_venues():
    result = evaluate(["NYSE:SPY", "NASDAQ:SPY", "CASH"], [0.4, 0.4, 0.2])
    assert result["numeric_screen_passed"] is True
    assert result["broker_execution_allowed"] is False
