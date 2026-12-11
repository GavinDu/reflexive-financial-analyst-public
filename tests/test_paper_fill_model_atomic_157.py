"""#157: isolated conservative per-bar paper fills, no live venue truth."""

from __future__ import annotations

from copy import deepcopy

import pytest

from reflexive.research.paper_fills import FillAssumptions, simulate_limit_fill


def order(**updates):
    data = {
        "order_id": "paper-157",
        "symbol": "SPY",
        "side": "BUY",
        "quantity": 300.0,
        "limit_price": 101.0,
        "lot_size": 1,
        "submitted_at": "2026-11-06T14:00:00Z",
    }
    return data | updates


def bar(**updates):
    data = {
        "symbol": "SPY",
        "start_at": "2026-11-06T14:01:00Z",
        "end_at": "2026-11-06T14:02:00Z",
        "quote_asof": "2026-11-06T14:00:59Z",
        "bid": 99.9,
        "ask": 100.1,
        "volume": 10000.0,
        "volatility": 0.01,
        "halted": False,
    }
    return data | updates


def simulate(ticket=None, quote=None, assumptions=None, already_filled=0.0):
    return simulate_limit_fill(
        order() if ticket is None else ticket,
        bar() if quote is None else quote,
        assumptions=FillAssumptions() if assumptions is None else assumptions,
        already_filled=already_filled,
        evaluated_at="2026-11-06T14:03:00Z",
    )


def test_later_bar_modeled_limit_partial_is_deterministic_and_nonauthorizing():
    ticket, quote = order(), bar()
    prior_order, prior_bar = deepcopy(ticket), deepcopy(quote)
    a = simulate(ticket, quote)
    b = simulate(ticket, quote)
    assert a == b
    assert ticket == prior_order and quote == prior_bar
    assert a["status"] == "paper_simulated_partial"
    assert a["filled_quantity"] == 200
    assert a["remaining_quantity"] == 100
    assert 100.1 < a["fill_price"] <= ticket["limit_price"]
    assert a["commission"] > 0
    assert a["fills_are_synthetic_model_only"] is True
    for key in (
        "native_nautilus_subfill_stream_attested",
        "original_broker_fill_attested",
        "venue_queue_priority_attested",
        "promotion_authorized",
        "broker_execution_allowed",
    ):
        assert a[key] is False


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"ask": 102}, "limit_not_marketable_after_modeled_impact"),
        ({"halted": True}, "market_halted"),
        ({"halted": "false"}, "missing_or_invalid_market_halt_status"),
        ({"quote_asof": "2026-11-05T12:00:00Z"}, "stale_or_future_quote"),
        ({"quote_asof": "2026-11-06T14:01:02Z"}, "stale_or_future_quote"),
        ({"end_at": "2026-11-06T18:00:00Z"}, "future_bar_or_order_time_mismatch"),
        ({"volume": 0}, "missing_or_invalid_paper_fill_inputs"),
        ({"bid": "99.9"}, "missing_or_invalid_paper_fill_inputs"),
        ({"volatility": float("nan")}, "missing_or_invalid_paper_fill_inputs"),
    ],
)
def test_stale_quote_closed_bar_halt_or_invalid_data_never_fills(change, reason):
    out = simulate(quote=bar(**change))
    assert out["status"] == "blocked"
    assert out["filled_quantity"] == 0.0
    assert out["reason_code"] == reason
    assert out["original_broker_fill_attested"] is False


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"submitted_at": "2026-11-06T14:02:01Z"}, "future_bar_or_order_time_mismatch"),
        ({"quantity": True}, "missing_or_invalid_paper_fill_inputs"),
        ({"limit_price": "101"}, "missing_or_invalid_paper_fill_inputs"),
        ({"lot_size": False}, "missing_or_invalid_paper_fill_inputs"),
        ({"lot_size": 0}, "missing_or_invalid_paper_fill_inputs"),
        ({"quantity": 300.5}, "unaligned_order_or_past_fill_lots"),
    ],
)
def test_invalid_lot_order_or_future_entry_cannot_claim_a_fill(changes, reason):
    result = simulate(ticket=order(**changes))
    assert result["filled_quantity"] == 0.0
    assert result["reason_code"] == reason
    assert result["broker_execution_allowed"] is False


def test_partial_to_full_remaining_lot_and_fee_floor_stay_conservative():
    partial = simulate()
    finished = simulate(
        ticket=order(commission_bps=25), already_filled=partial["filled_quantity"]
    )
    assert finished["status"] == "paper_simulated_full"
    assert finished["filled_quantity"] == 100
    assert finished["remaining_quantity"] == 0
    assert finished["commission_assumption_bps"] == 25
    assert finished["broker_execution_allowed"] is False


@pytest.mark.parametrize(
    "bad",
    [
        {"max_participation": float("nan")},
        {"max_participation": 0.5},
        {"commission_bps": float("inf")},
        {"max_quote_age_seconds": True},
        {"max_quote_age_seconds": 86401},
    ],
)
def test_untrusted_simulation_policy_cannot_disable_risk_boundaries(bad):
    with pytest.raises(ValueError, match="invalid fill assumptions"):
        FillAssumptions(**bad)
