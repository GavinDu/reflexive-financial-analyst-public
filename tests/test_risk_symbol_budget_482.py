"""#482 bounded asset IDs before any Unicode normalization or risk work."""

from copy import deepcopy

import pytest

from reflexive.research.final_target_risk import (
    FinalTargetRiskPolicy,
    assess_final_target,
)


def assess(symbol):
    policy = FinalTargetRiskPolicy(
        min_cash_weight=0.0,
        max_single_risky_weight=1.0,
        max_gross_leverage=1.0,
        max_scenario_cvar_loss=0.1,
        tail_confidence=0.95,
        max_quote_age_seconds=60,
        min_scenarios=20,
    )
    payload = {
        "assets": [symbol, "CASH"],
        "weights": [0.5, 0.5],
        "scenarios": [[0.0, 0.0]] * 40,
        "quotes": {symbol: {"price": 100.0, "observed_at": "2026-11-19T12:00:00Z"}},
        "decision_asof": "2026-11-19T12:00:30Z",
        "policy": policy,
    }
    orig = deepcopy(payload)
    result = assess_final_target(**payload)
    assert payload == orig
    for key in (
        "new_risk_authorized",
        "broker_execution_allowed",
        "scenario_source_truth_attested",
        "quote_source_truth_attested",
    ):
        assert result[key] is False
    return result


@pytest.mark.parametrize(
    "symbol",
    [
        "A" * 129,
        "NYSE:" + "B" * 124,  # 129 source code points
        "𝖲" * 129,  # supplementary-plane source, 129 Unicode code points
        "C" * 100_000,  # limit evaluated before normalization of giant source
        "Ⓢ" * 129,  # NFKC compatibility source token
    ],
)
def test_oversized_symbol_rejected_at_source_risk_boundary(symbol):
    report = assess(symbol)
    assert report["numeric_screen_passed"] is False
    assert report["reason_codes"] == ["invalid_final_target_inputs"]
    assert report["metrics"] == {}


@pytest.mark.parametrize(
    "symbol",
    [
        "A" * 128,
        "NYSE:" + "B" * 123,  # 128 source code points
        "𝖲" * 128,
        "BRK.B",
        "NASDAQ:QQQ",
    ],
)
def test_accepted_boundaries_remain_pure_research(symbol):
    result = assess(symbol)
    assert result["numeric_screen_passed"] is True
    assert result["reason_codes"] == [
        "numeric_screen_only_independent_approval_required"
    ]


class ForbiddenStrip(str):
    def strip(self, *args, **kwargs):
        raise AssertionError("never inspect oversized source symbol string")


def test_giant_source_symbol_denied_before_whitespace_strip():
    # Untrusted Python API callers should not force unbounded normalization
    # after the source size is known to be unacceptably large.
    symbol = ForbiddenStrip("D" * 500)
    report = assess(symbol)
    assert report["numeric_screen_passed"] is False
    assert report["reason_codes"] == ["invalid_final_target_inputs"]
