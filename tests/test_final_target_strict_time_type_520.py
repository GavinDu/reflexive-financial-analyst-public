"""#520 adversarial timestamp subclasses cannot forge observed quote freshness."""

from __future__ import annotations

import pytest

from reflexive.research.final_target_risk import (
    FinalTargetRiskPolicy,
    assess_final_target,
)


class ForgedTime(str):
    def __new__(cls, underlying: str, fake: str):
        obj = str.__new__(cls, underlying)
        obj.fake = fake
        return obj

    def replace(self, old, new, *args):
        # This is a malicious source-clock lookup, not a proper timestamp.
        return self.fake


class ExplodingTime(str):
    def replace(self, *args):
        raise AssertionError("untrusted timestamp method must not execute")


NOW = "2026-11-20T10:00:30Z"
FRESH = "2026-11-20T10:00:00Z"
STALE = "2026-11-19T10:00:00Z"


def screen(*, quote_at=FRESH, decision_asof=NOW):
    policy = FinalTargetRiskPolicy(
        min_cash_weight=0.0,
        max_single_risky_weight=1.0,
        max_gross_leverage=1.0,
        max_scenario_cvar_loss=0.10,
        tail_confidence=0.95,
        max_quote_age_seconds=60,
        min_scenarios=20,
    )
    result = assess_final_target(
        assets=["SPY", "CASH"],
        weights=[0.5, 0.5],
        scenarios=[[-0.1, 0.0]] * 40,
        quotes={"SPY": {"price": 100.0, "observed_at": quote_at}},
        decision_asof=decision_asof,
        policy=policy,
    )
    assert result["broker_execution_allowed"] is False
    assert result["new_risk_authorized"] is False
    assert result["quote_source_truth_attested"] is False
    assert result["scenario_source_truth_attested"] is False
    return result


def test_plain_fresh_quote_still_screened_numerically():
    assert screen()["numeric_screen_passed"] is True


def test_plain_stale_quote_still_rejected():
    result = screen(quote_at=STALE)
    assert result["numeric_screen_passed"] is False
    assert "stale_or_future_quote" in result["reason_codes"]


@pytest.mark.parametrize(
    "real,fake",
    [
        (STALE, "2026-11-20T10:00:00+00:00"),
        ("2026-11-20T10:05:00Z", "2026-11-20T10:00:00+00:00"),
        ("2026-11-20T10:00:00Z", "2026-11-20T10:00:00+00:00"),
    ],
)
def test_untrusted_quote_clock_str_subclass_cannot_forge_freshness(real, fake):
    result = screen(quote_at=ForgedTime(real, fake))
    assert result["numeric_screen_passed"] is False
    assert "invalid_or_missing_quote" in result["reason_codes"]


@pytest.mark.parametrize(
    "original,lie",
    [
        ("2026-11-19T10:00:30Z", "2026-11-20T10:00:30+00:00"),
        ("2026-11-21T10:00:30Z", "2026-11-20T10:00:30+00:00"),
    ],
)
def test_untrusted_decision_clock_str_subclass_cannot_forge_asof(original, lie):
    result = screen(decision_asof=ForgedTime(original, lie))
    assert result["numeric_screen_passed"] is False
    assert result["reason_codes"] == ["invalid_final_target_inputs"]
    assert result["metrics"] == {}


@pytest.mark.parametrize("which", ["quote", "decision"])
def test_str_subclass_exception_cannot_escape_risk_boundary(which):
    if which == "quote":
        report = screen(quote_at=ExplodingTime(STALE))
        assert "invalid_or_missing_quote" in report["reason_codes"]
    else:
        report = screen(decision_asof=ExplodingTime(NOW))
        assert report["reason_codes"] == ["invalid_final_target_inputs"]
    assert report["numeric_screen_passed"] is False


def test_regular_iso_offsets_and_timezone_arithmetic_remain_accepted():
    assert screen(quote_at="2026-11-20T05:00:00-05:00")["numeric_screen_passed"] is True


def test_valid_source_contract_always_retains_report_schema():
    report = screen()
    assert report["schema"] == "rfa/final-target-risk-screen/1"
    assert report["reason_codes"] == [
        "numeric_screen_only_independent_approval_required"
    ]
