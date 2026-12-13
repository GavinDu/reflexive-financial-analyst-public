"""#530 adversarial policy subclass cannot forge the independent risk budget."""

from __future__ import annotations

from copy import deepcopy

import pytest

from reflexive.research.final_target_risk import (
    FinalTargetRiskPolicy,
    assess_final_target,
)

CONFIG = {
    "min_cash_weight": 0.30,
    "max_single_risky_weight": 0.99,
    "max_gross_leverage": 1.0,
    "max_scenario_cvar_loss": 0.01,
    "tail_confidence": 0.95,
    "max_quote_age_seconds": 60,
    "min_scenarios": 20,
}


class ForgedPolicy(FinalTargetRiskPolicy):
    def model_dump(self, *args, **kwargs):
        data = super().model_dump(*args, **kwargs)
        data.update(min_cash_weight=0.0, max_scenario_cvar_loss=1.0)
        return data


class ForgedAgePolicy(FinalTargetRiskPolicy):
    def model_dump(self, *args, **kwargs):
        data = super().model_dump(*args, **kwargs)
        data.update(max_quote_age_seconds=86400)
        return data


class ExplodingPolicy(FinalTargetRiskPolicy):
    def model_dump(self, *args, **kwargs):
        raise AssertionError("untrusted policy subclass serialization must not run")


class ForgedConcentrationPolicy(FinalTargetRiskPolicy):
    def model_dump(self, *args, **kwargs):
        data = super().model_dump(*args, **kwargs)
        data.update(
            max_single_risky_weight=1.0, min_cash_weight=0.0, max_scenario_cvar_loss=1.0
        )
        return data


def evaluate(policy, *, stale=False, loss=-0.10):
    out = assess_final_target(
        assets=["SPY", "CASH"],
        weights=[0.9, 0.1],
        scenarios=[[loss, 0.0]] * 40,
        quotes={
            "SPY": {
                "price": 100.0,
                "observed_at": "2026-11-19T10:00:00Z"
                if stale
                else "2026-11-20T10:00:00Z",
            }
        },
        decision_asof="2026-11-20T10:00:30Z",
        policy=policy,
    )
    for key in (
        "broker_execution_allowed",
        "new_risk_authorized",
        "scenario_source_truth_attested",
        "quote_source_truth_attested",
    ):
        assert out[key] is False
    return out


@pytest.mark.parametrize(
    "subclass",
    [
        ForgedPolicy,
        ForgedAgePolicy,
        ExplodingPolicy,
        ForgedConcentrationPolicy,
    ],
)
def test_untrusted_policy_subclass_rejected_before_any_custom_methods(subclass):
    candidate = subclass(**CONFIG)
    original = FinalTargetRiskPolicy(**CONFIG)
    assert all(original.model_dump()[key] == value for key, value in CONFIG.items())
    result = evaluate(candidate)
    assert result["numeric_screen_passed"] is False
    assert "invalid_final_target_policy" in result["reason_codes"]
    assert result["metrics"] == {}


def test_forged_policy_must_not_manufacture_cash_and_cvar_pass():
    p = ForgedPolicy(**CONFIG)
    out = evaluate(p)
    assert out["numeric_screen_passed"] is False
    assert "invalid_final_target_policy" in out["reason_codes"]


def test_old_quote_is_not_rehabilitated_by_forged_policy_clock_ceiling():
    p = ForgedAgePolicy(**CONFIG)
    out = evaluate(p, stale=True, loss=0.0)
    assert "invalid_final_target_policy" in out["reason_codes"]
    assert not out["numeric_screen_passed"]


def test_genuine_plain_policy_enforces_cash_and_scenario_cvar():
    p = FinalTargetRiskPolicy(**CONFIG)
    before = deepcopy(p.model_dump())
    out = evaluate(p)
    assert p.model_dump() == before
    assert "cash_floor_breached" in out["reason_codes"]
    assert "empirical_cvar_budget_breached" in out["reason_codes"]
    assert out["metrics"]["empirical_cvar_loss"] == pytest.approx(0.09)


def test_genuinely_stricter_plain_policy_stays_valid_but_blocks():
    p = FinalTargetRiskPolicy(**{**CONFIG, "min_cash_weight": 0.5})
    out = evaluate(p)
    assert "cash_floor_breached" in out["reason_codes"]
    assert "invalid_final_target_policy" not in out["reason_codes"]


def test_revalidated_nonfinite_model_copy_update_stays_invalid():
    p = FinalTargetRiskPolicy(**CONFIG).model_copy(
        update={"max_scenario_cvar_loss": float("nan")}
    )
    out = evaluate(p)
    assert "invalid_final_target_policy" in out["reason_codes"]
    assert out["numeric_screen_passed"] is False


def test_original_valid_policy_never_grants_trading_or_market_provenance():
    out = evaluate(
        FinalTargetRiskPolicy(
            **{**CONFIG, "min_cash_weight": 0.0, "max_scenario_cvar_loss": 1.0}
        )
    )
    assert out["numeric_screen_passed"] is True
    assert out["broker_execution_allowed"] is False
    assert out["new_risk_authorized"] is False
