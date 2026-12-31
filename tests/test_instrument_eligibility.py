"""Instrument profiles and the three eligibility levels (ARC-03, ARC-04).

A research-only asset cannot be sized from its data, so the allocator keeps it at today's
weight; missing or malformed profiles stop the proposal instead of being guessed.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

from rfa.orders import apply as orders

sys.path.insert(0, str(Path(__file__).parent))
from pydantic import ValidationError
from test_discovery_and_orders import _doc as _order_doc

from data_loader.providers.schema import (
    RECORD_MODELS,
    Eligibility,
    InstrumentProfile,
    RecordKind,
)
from rfa.allocate import apply as allocate
from rfa.constrain import apply as constrain
from rfa.eligibility import below_implementation, research_only

WHEN = "2026-12-28T00:00:00Z"


def _profile(ticker, eligibility="implementation", **kw):
    base = {
        "instrument_id": ticker,
        "asset_family": "equity",
        "instrument_type": "etf",
        "valuation_calendar": "exchange_days",
        "liquidity": "daily",
        "eligibility": eligibility,
        "eligibility_reason": "" if eligibility == "implementation" else "stale marks",
        "valid_from": WHEN,
        "set_by": "owner",
    }
    return {**base, **kw}


def test_paper_orders_skip_an_asset_below_implementation():
    doc = _order_doc()
    doc["instruments"] = {
        "SPY": _profile("SPY", valid_from="2026-01-01T00:00:00Z"),
        "GLD": _profile("GLD", "portfolio", valid_from="2026-01-01T00:00:00Z"),
    }
    plan = orders(doc)["order_plan"]
    assert not any(order["symbol"] == "GLD" for order in plan["orders"])
    assert {"symbol": "GLD", "reason_code": "instrument_below_implementation"} in plan["blocked"]
    assert any(order["symbol"] == "SPY" for order in plan["orders"])


def test_paper_orders_without_profiles_are_unchanged():
    plan = orders(_order_doc())["order_plan"]
    assert {order["symbol"] for order in plan["orders"]} == {"SPY", "GLD"}


def test_paper_orders_stop_on_a_missing_profile():
    doc = _order_doc()
    doc["instruments"] = {
        "SPY": _profile("SPY", valid_from="2026-01-01T00:00:00Z"),
    }
    plan = orders(doc)["order_plan"]
    assert plan["reason_code"] in {"missing_instrument_profile", "independent_final_target_gate_did_not_pass"}
    assert plan["orders"] == []


def test_below_implementation_levels():
    assert below_implementation(
        {"VT": _profile("VT", "portfolio"), "BND": _profile("BND")},
        ["CASH", "VT", "BND"],
    ) == [1]
    assert below_implementation(None, ["VT"]) == []


def test_profile_is_a_published_record_kind():
    assert RECORD_MODELS[RecordKind.INSTRUMENT_PROFILE] is InstrumentProfile
    p = InstrumentProfile.model_validate(
        _profile("BTC-USD", "portfolio", asset_family="digital_asset",
                 instrument_type="spot", valuation_calendar="every_day",
                 eligibility_reason="no custody arranged"))
    assert p.eligibility is Eligibility.PORTFOLIO


@pytest.mark.parametrize(
    "change",
    [
        {"eligibility": "portfolio", "eligibility_reason": ""},  # below implementation, no reason
        {"liquidity": "monthly"},  # trade proposals need daily liquidity
        {"asset_family": "derivative", "eligibility": "portfolio"},  # derivatives: research only
        {"currency": "usd"},
        {"instrument_id": "vt"},
        {"instrument_type": "Fund Of Funds"},
        {"valid_from": "2026-12-28T00:00:00"},  # no time zone
        {"surprise": 1},
    ],
)
def test_bad_profiles_are_refused(change):
    with pytest.raises(ValidationError):
        InstrumentProfile.model_validate({**_profile("VT"), **change})


def _scenarios(seed=5, months=120):
    rng = np.random.default_rng(seed)
    return (rng.normal(0.004, 1.0, (months, 3)) * np.array([0.0, 0.045, 0.015])).tolist()


def _doc(instruments=None, mu=(0.0, 0.02, 0.0), **allocation):
    assets = ["CASH", "VT", "BND"]
    held = {"CASH": 0.5, "VT": 0.3, "BND": 0.2}
    doc = {
        "book": {"positions": [{"ticker": a, "weight": held[a]} for a in assets],
                 "total_market_value": 1.0},
        "policy": {"allocation": {"es_budget": 0.5, "cost": [0, 5e-4, 5e-4], **allocation}},
        "strategic": {"assets": assets, "mu": list(mu)},
        "scenarios": {"assets": assets, "returns": _scenarios()},
    }
    if instruments is not None:
        doc["instruments"] = instruments
    return doc


def _weights(out):
    p = out["proposal"]
    return dict(zip(p["assets"], p["weights"], strict=True))


def test_without_profiles_nothing_changes():
    plain = allocate(_doc())["proposal"]
    profiled = allocate(_doc({"VT": _profile("VT"), "BND": _profile("BND")}))["proposal"]
    assert plain["status"] == profiled["status"] == "candidate"
    assert plain["weights"] == pytest.approx(profiled["weights"], abs=1e-9)
    assert profiled["research_only_held"] == []


def test_a_research_only_asset_stays_at_todays_weight():
    # The view favours VT, which would normally be bought; research-only, it stays at 30%.
    free = _weights(allocate(_doc()))
    assert free["VT"] > 0.3 + 1e-6
    out = allocate(_doc({"VT": _profile("VT", "research"), "BND": _profile("BND")}))
    assert out["proposal"]["status"] == "candidate"
    assert _weights(out)["VT"] == pytest.approx(0.3, abs=1e-9)
    assert out["proposal"]["research_only_held"] == ["VT"]


def test_portfolio_level_is_enough_to_allocate():
    out = allocate(_doc({"VT": _profile("VT", "portfolio"), "BND": _profile("BND")}))
    assert _weights(out) == pytest.approx(_weights(allocate(_doc())), abs=1e-9)


@pytest.mark.parametrize(
    ("instruments", "reason"),
    [
        ({"VT": _profile("VT")}, "missing_instrument_profile"),
        ({"VT": _profile("VT"), "BND": {"instrument_id": "BND"}}, "invalid_instrument_profiles"),
        ({"VT": _profile("VT"), "BND": _profile("AGG")}, "invalid_instrument_profiles"),
        (["VT", "BND"], "invalid_instrument_profiles"),
    ],
)
def test_missing_or_bad_profiles_stop_the_proposal(instruments, reason):
    assert allocate(_doc(instruments))["proposal"] == {"status": "not_ready", "reason_code": reason}


def test_a_target_that_needs_a_research_only_asset_to_move_is_infeasible():
    out = allocate(_doc(
        {"VT": _profile("VT", "research"), "BND": _profile("BND")},
        target_weights={"CASH": 0.1, "VT": 0.6, "BND": 0.3}, target_band=0.05,
    ))
    assert out["proposal"] == {
        "status": "infeasible",
        "reason_code": "limits_need_a_research_only_asset_to_move",
    }


def test_locked_instrument_cannot_be_portfolio_eligible():
    with pytest.raises(ValidationError, match="locked"):
        InstrumentProfile.model_validate(_profile("VT", "portfolio", liquidity="locked"))


def test_locked_instrument_can_be_research_only():
    profile = InstrumentProfile.model_validate(
        _profile("VT", "research", liquidity="locked")
    )
    assert profile.eligibility is Eligibility.RESEARCH


def test_profile_valid_from_is_enforced_against_allocation_asof():
    instruments = {"VT": _profile("VT"), "BND": _profile("BND")}

    before = allocate({**_doc(instruments), "asof": "2026-12-27T23:59:59Z"})
    equal = allocate({**_doc(instruments), "asof": WHEN})
    after = allocate({**_doc(instruments), "asof": "2026-12-29T00:00:00Z"})

    assert before["proposal"] == {
        "status": "not_ready",
        "reason_code": "instrument_profile_not_in_force_yet",
    }
    assert equal["proposal"]["status"] == "candidate"
    assert after["proposal"]["status"] == "candidate"


def test_naive_asof_is_interpreted_as_utc():
    instruments = {"VT": _profile("VT"), "BND": _profile("BND")}
    assert research_only(instruments, ["VT", "BND"], "2026-12-28T00:00:00") == []


@pytest.mark.parametrize("asof", ["not a date", 20261228])
def test_invalid_asof_stops_profile_validation(asof):
    instruments = {"VT": _profile("VT"), "BND": _profile("BND")}
    assert allocate({**_doc(instruments), "asof": asof})["proposal"] == {
        "status": "not_ready",
        "reason_code": "invalid_instrument_profiles",
    }


def test_absent_asof_preserves_existing_allocation_behavior():
    instruments = {"VT": _profile("VT"), "BND": _profile("BND")}
    assert allocate(_doc(instruments))["proposal"]["status"] == "candidate"


def test_missing_instruments_skips_asof_validation():
    assert research_only(None, ["VT"], "garbage") == []


def test_a_floor_that_leaves_no_room_for_a_held_research_asset_is_infeasible():
    doc = _doc({"VT": _profile("VT", "research"), "BND": _profile("BND")})
    doc["policy"]["constraints"] = {"min_weights": {"BND": 0.75}}
    assert allocate(doc)["proposal"] == {
        "status": "infeasible",
        "reason_code": "limits_need_a_research_only_asset_to_move",
    }


def test_caps_that_cannot_reach_full_with_a_held_research_asset_are_infeasible():
    doc = _doc({"VT": _profile("VT", "research"), "BND": _profile("BND")})
    doc["policy"]["constraints"] = {"max_weights": {"CASH": 0.4, "BND": 0.2}}
    assert allocate(doc)["proposal"] == {
        "status": "infeasible",
        "reason_code": "limits_need_a_research_only_asset_to_move",
    }


def test_an_asof_without_a_zone_is_read_as_utc():
    doc = _doc({"VT": _profile("VT"), "BND": _profile("BND")})
    doc["asof"] = "2026-12-27T23:00:00"
    assert allocate(doc)["proposal"] == {
        "status": "not_ready",
        "reason_code": "instrument_profile_not_in_force_yet",
    }


MOVED = {
    "status": "candidate",
    "assets": ["CASH", "VT", "BND"],
    "weights": [0.4, 0.4, 0.2],
}


def test_constrain_passes_an_allocation_that_holds_a_research_only_asset():
    doc = _doc({"VT": _profile("VT", "research"), "BND": _profile("BND")})
    assert constrain(allocate(doc))["proposal"]["constraint_status"] == "passed"


def test_constrain_blocks_a_plan_that_moves_a_research_only_asset():
    doc = _doc({"VT": _profile("VT", "research"), "BND": _profile("BND")})
    doc["proposal"] = dict(MOVED)
    p = constrain(doc)["proposal"]
    assert p["status"] == "infeasible"
    assert p["constraint_status"] == "blocked"
    assert "research_only_position_modified" in p["reason_codes"]


def test_constrain_lets_an_implementation_asset_move():
    doc = _doc({"VT": _profile("VT"), "BND": _profile("BND")})
    doc["proposal"] = dict(MOVED)
    assert "research_only_position_modified" not in constrain(doc)["proposal"].get("reason_codes", [])


def test_constrain_blocks_a_missing_profile():
    doc = _doc({"VT": _profile("VT", "research")})
    doc["proposal"] = dict(MOVED)
    assert "missing_instrument_profile" in constrain(doc)["proposal"]["reason_codes"]


def test_constrain_without_profiles_does_not_check_eligibility():
    doc = _doc()
    doc["proposal"] = dict(MOVED)
    assert "research_only_position_modified" not in constrain(doc)["proposal"].get("reason_codes", [])
