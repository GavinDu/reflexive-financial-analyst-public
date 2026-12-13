"""#522: asset type spoofing must not manufacture a CASH funding sleeve."""

from __future__ import annotations

import pytest

from reflexive.research.final_target_risk import (
    FinalTargetRiskPolicy,
    assess_final_target,
)


class MissingCashAliasList(list):
    def count(self, item):
        if item == "CASH":
            return 1
        return super().count(item)

    def index(self, item):
        if item == "CASH":
            return 1
        return super().index(item)


class MisleadingAssetList(list):
    def count(self, item):
        if item == "CASH":
            return 1
        return super().count(item)

    def index(self, item):
        if item == "CASH":
            return 0
        return super().index(item)


class BombList(list):
    def count(self, item):
        raise AssertionError("never call adversarial source list methods")


class PretendCash(str):
    def __eq__(self, other):
        if other == "CASH":
            return True
        return str.__eq__(self, other)

    def __hash__(self):
        return hash("CASH")


class BombAsset(str):
    def strip(self, *args):
        raise AssertionError("never call adversarial asset methods")


POLICY = FinalTargetRiskPolicy(
    min_cash_weight=0.1,
    max_single_risky_weight=0.8,
    max_gross_leverage=1.0,
    max_scenario_cvar_loss=0.1,
    tail_confidence=0.95,
    max_quote_age_seconds=60,
    min_scenarios=20,
)


def screen(assets, *, quotes=None):
    if quotes is None:
        quotes = {
            "SPY": {"price": 100.0, "observed_at": "2026-11-20T10:00:00Z"},
            "QQQ": {"price": 100.0, "observed_at": "2026-11-20T10:00:00Z"},
        }
    return assess_final_target(
        assets=assets,
        weights=[0.5, 0.5],
        scenarios=[[-0.1, 0.0]] * 40,
        quotes=quotes,
        decision_asof="2026-11-20T10:00:30Z",
        policy=POLICY,
    )


def assert_reject(out):
    assert out["numeric_screen_passed"] is False
    assert out["reason_codes"] == ["invalid_final_target_inputs"]
    assert out["metrics"] == {}
    for name in (
        "broker_execution_allowed",
        "new_risk_authorized",
        "quote_source_truth_attested",
        "scenario_source_truth_attested",
    ):
        assert out[name] is False


def test_list_subclass_must_not_make_qqq_look_like_cash():
    out = screen(MissingCashAliasList(["SPY", "QQQ"]))
    assert_reject(out)


def test_list_subclass_must_not_reassign_cash_index():
    out = screen(MisleadingAssetList(["SPY", "QQQ"]))
    assert_reject(out)


def test_list_subclass_cannot_execute_hostile_methods():
    assert_reject(screen(BombList(["SPY", "QQQ"])))


@pytest.mark.parametrize(
    "asset",
    [
        PretendCash("QQQ"),
        PretendCash("CASH"),
        BombAsset("QQQ"),
        BombAsset("SPY"),
    ],
)
def test_str_subclass_asset_cannot_forge_cash_equality_or_methods(asset):
    assert_reject(
        screen(
            ["SPY", asset],
            quotes={"SPY": {"price": 100.0, "observed_at": "2026-11-20T10:00:00Z"}},
        )
    )


@pytest.mark.parametrize(
    "assets",
    [
        ["SPY", "QQQ"],
        ["SPY"],
        ["SPY", "cash"],
        ["SPY", "CASH "],
    ],
)
def test_plain_missing_or_aliased_cash_still_rejected(assets):
    assert_reject(screen(assets))


def test_real_cash_and_risky_security_remain_research_only():
    out = screen(
        ["SPY", "CASH"],
        quotes={"SPY": {"price": 100.0, "observed_at": "2026-11-20T10:00:00Z"}},
    )
    assert out["numeric_screen_passed"] is True
    assert out["metrics"]["cash_weight"] == 0.5
    assert out["reason_codes"] == ["numeric_screen_only_independent_approval_required"]
    assert out["new_risk_authorized"] is False
    assert out["broker_execution_allowed"] is False


def test_cash_qualified_security_not_reservation_bucket():
    out = screen(
        ["CASH.ETF", "CASH"],
        quotes={"CASH.ETF": {"price": 100.0, "observed_at": "2026-11-20T10:00:00Z"}},
    )
    assert out["numeric_screen_passed"] is True
    assert out["metrics"]["max_risky_weight"] == 0.5
    assert out["broker_execution_allowed"] is False
