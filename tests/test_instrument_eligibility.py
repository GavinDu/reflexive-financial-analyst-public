"""Instrument profiles and the three eligibility levels (ARC-03, ARC-04).

A research-only asset cannot be sized from its data, so the allocator keeps it at today's
weight; missing or malformed profiles stop the proposal instead of being guessed.
"""

import numpy as np
import pytest
from pydantic import ValidationError

from data_loader.providers.schema import (
    RECORD_MODELS,
    Eligibility,
    InstrumentProfile,
    RecordKind,
)
from rfa.allocate import apply as allocate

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
