"""PIT modeled fill assumptions must remain validated after construction.

Research-only, no broker or venue fill attestation.
"""
from dataclasses import replace
from types import SimpleNamespace

import pytest

import reflexive.research.paper_fills as fills
from reflexive.research.paper_fills import FillAssumptions, simulate_limit_fill


def order(**updates):
    return {
        "symbol": "SPY", "side": "BUY", "quantity": 100.0,
        "limit_price": 105.0, "lot_size": 1,
        "submitted_at": "2026-11-19T14:00:00+00:00",
    } | updates


def bar(**updates):
    return {
        "symbol": "SPY", "start_at": "2026-11-19T14:01:00+00:00",
        "end_at": "2026-11-19T14:02:00+00:00",
        "quote_asof": "2026-11-19T14:00:59+00:00",
        "halted": False, "bid": 99.9, "ask": 100.1,
        "volume": 10000.0, "volatility": 0.01,
    } | updates


def run(a, *, data=None, ticket=None):
    result = simulate_limit_fill(
        order() if ticket is None else ticket,
        bar() if data is None else data,
        assumptions=a, evaluated_at="2026-11-19T14:03:00+00:00",
    )
    assert result["fills_are_synthetic_model_only"] is True
    for key in ("broker_execution_allowed", "original_broker_fill_attested",
                "native_nautilus_subfill_stream_attested", "promotion_authorized"):
        assert result[key] is False
    return result


def assert_bad(a, *, data=None):
    result=run(a, data=data)
    assert result["status"] == "blocked"
    assert result["reason_code"] == "missing_or_invalid_paper_fill_inputs"
    assert result["filled_quantity"] == 0
    assert result["commission"] == 0


def test_valid_unchanged_assumptions_fill_remains_research_only():
    result=run(FillAssumptions())
    assert result["status"] in ("paper_simulated_full", "paper_simulated_partial")
    assert result["filled_quantity"] == 100.0
    assert result["commission"] > 0


@pytest.mark.parametrize("field,forged", [
    ("max_quote_age_seconds", float("inf")),
    ("max_quote_age_seconds", 86401),
    ("max_quote_age_seconds", True),
    ("max_participation", 1.0),
    ("max_participation", True),
    ("impact_coefficient", -10.0),
    ("impact_coefficient", True),
    ("commission_bps", -1000.0),
    ("commission_bps", True),
    ("commission_bps", 1001.0),
])
def test_post_construction_invalid_assumptions_fail_closed(field,forged):
    assumption=FillAssumptions()
    with pytest.raises((AttributeError, TypeError)):
        setattr(assumption,field,forged)
    object.__setattr__(assumption,field,forged)
    assert_bad(assumption)


def test_stale_quote_cannot_be_revalidated_by_forged_unbounded_age():
    stale_bar=bar(quote_asof="2026-11-19T13:00:59+00:00")
    old=run(FillAssumptions(),data=stale_bar)
    assert old["reason_code"]=="stale_or_future_quote"
    a=FillAssumptions()
    object.__setattr__(a,"max_quote_age_seconds",float("inf"))
    assert_bad(a, data=stale_bar)


def test_synthetic_fee_cannot_be_negative_due_to_mutated_assumptions():
    a=FillAssumptions()
    object.__setattr__(a,"commission_bps",-100.0)
    assert_bad(a)


def test_arbitrary_assumption_like_object_cannot_silently_supply_inputs():
    x=SimpleNamespace(**FillAssumptions().__dict__)
    assert_bad(x)


def test_interleaving_after_initial_ingress_cannot_rewrite_modeled_economics(monkeypatch):
    a=FillAssumptions()
    canonical=run(FillAssumptions())
    original=fills._utc
    saw=[False]
    def tamper_later(clock):
        value=original(clock)
        if clock=="2026-11-19T14:00:59+00:00" and not saw[0]:
            saw[0]=True
            object.__setattr__(a,"impact_coefficient",-10.0)
            object.__setattr__(a,"commission_bps",-100.0)
            object.__setattr__(a,"max_participation",0.1)
        return value
    monkeypatch.setattr(fills,"_utc",tamper_later)
    report=run(a)
    assert saw==[True]
    assert report==canonical


def test_explicit_valid_policy_changes_effective_economics():
    base=run(FillAssumptions())
    changed=run(replace(FillAssumptions(), commission_bps=10.0))
    assert changed["commission"] > base["commission"]
    assert changed["commission_assumption_bps"] == 10.0
