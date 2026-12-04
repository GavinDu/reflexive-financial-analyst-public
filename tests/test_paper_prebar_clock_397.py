"""Quote and order intent must predate the closed aggregate bar.

These are local modeled-only bars, never original exchange/broker evidence.
"""
from copy import deepcopy

import pytest

from reflexive.research.paper_fills import FillAssumptions, simulate_limit_fill


def order(**change):
    return {
        "order_id": "source-clock-397", "symbol": "SPY", "side": "BUY",
        "quantity": 10.0, "limit_price": 101.0, "lot_size": 1.0,
        "submitted_at": "2026-11-06T14:00:00+00:00",
    } | change


def bar(**change):
    return {
        "symbol": "SPY", "start_at": "2026-11-06T14:01:00+00:00",
        "end_at": "2026-11-06T14:02:00+00:00",
        "quote_asof": "2026-11-06T14:00:59+00:00",
        "bid": 99.9, "ask": 100.1, "volume": 10000.0,
        "volatility": 0.0, "halted": False,
    } | change


def evaluate(ticket=None, candle=None, *, assumptions=None):
    return simulate_limit_fill(
        ticket if ticket is not None else order(),
        candle if candle is not None else bar(),
        assumptions=assumptions or FillAssumptions(),
        evaluated_at="2026-11-06T14:03:00+00:00",
    )


def assert_blocked(out, code):
    assert out["status"] == "blocked"
    assert out["reason_code"] == code
    assert out["filled_quantity"] == 0.0
    assert out["fill_price"] is None
    assert out["commission"] == 0.0
    assert out["original_broker_fill_attested"] is False
    assert out["broker_execution_allowed"] is False
    assert out["promotion_authorized"] is False


def test_bar_open_is_not_a_strictly_later_bar_than_order_submitted_at_open():
    out = evaluate(ticket=order(submitted_at="2026-11-06T14:01:00+00:00"))
    assert_blocked(out, "future_bar_or_order_time_mismatch")


def test_quote_stamped_exactly_at_bar_start_is_not_prebar_quote():
    out = evaluate(candle=bar(quote_asof="2026-11-06T14:01:00+00:00"))
    assert_blocked(out, "stale_or_future_quote")


def test_prebar_one_microsecond_order_and_quote_are_eligible():
    ticket = order(submitted_at="2026-11-06T14:00:59.999999+00:00")
    candle = bar(quote_asof="2026-11-06T14:00:59.999999+00:00")
    out = evaluate(ticket, candle)
    assert out["status"] == "paper_simulated_full"
    assert out["filled_quantity"] == 10
    assert out["broker_execution_allowed"] is False


def test_equal_bar_start_quote_in_another_timezone_is_still_refused():
    # Same instant as 14:01Z even though clock wall-time differs.
    out = evaluate(candle=bar(quote_asof="2026-11-06T09:01:00-05:00"))
    assert_blocked(out, "stale_or_future_quote")


def test_same_instant_order_in_another_timezone_is_still_refused():
    out = evaluate(ticket=order(submitted_at="2026-11-06T09:01:00-05:00"))
    assert_blocked(out, "future_bar_or_order_time_mismatch")


def test_quote_one_microsecond_later_than_bar_start_still_refused():
    out = evaluate(candle=bar(quote_asof="2026-11-06T14:01:00.000001Z"))
    assert_blocked(out, "stale_or_future_quote")


def test_regular_prebar_inputs_preserve_economics_and_immutability():
    ticket, candle = order(), bar()
    ticket_before, candle_before = deepcopy(ticket), deepcopy(candle)
    out = evaluate(ticket, candle)
    assert out["status"] == "paper_simulated_full"
    assert out["filled_quantity"] == 10.0
    assert out["fill_price"] == pytest.approx(100.1)
    assert ticket == ticket_before
    assert candle == candle_before
    assert out["fills_are_synthetic_model_only"] is True


def test_order_submitted_after_bar_open_remains_refused():
    out = evaluate(ticket=order(submitted_at="2026-11-06T14:01:00.000001Z"))
    assert_blocked(out, "future_bar_or_order_time_mismatch")


def test_stale_quote_still_refused_without_relabeling_as_open_boundaries():
    out = evaluate(candle=bar(quote_asof="2026-11-06T13:55:00+00:00"))
    assert_blocked(out, "stale_or_future_quote")
