"""#451: modeled end-of-bar fill must not rely on a stale prebar quote."""
from __future__ import annotations

from copy import deepcopy

import pytest

from reflexive.research.paper_fills import FillAssumptions, simulate_limit_fill


def order(side: str = "BUY") -> dict:
    return {
        "order_id": "age-451", "symbol": "SPY", "side": side,
        "quantity": 300.0,
        "limit_price": 101.0 if side == "BUY" else 98.0,
        "lot_size": 1, "submitted_at": "2026-11-06T14:00:00Z",
    }


def bar(**changes: object) -> dict:
    return {
        "symbol": "SPY", "start_at": "2026-11-06T14:01:00Z",
        "end_at": "2026-11-06T14:02:00Z",
        "quote_asof": "2026-11-06T14:00:59Z",
        "bid": 99.9, "ask": 100.1, "volume": 10000.0,
        "volatility": 0.01, "halted": False,
    } | changes


def simulate(*, age: int = 120, quote: dict | None = None,
             side: str = "BUY",
             evaluated: str = "2026-11-06T14:03:00Z") -> dict:
    return simulate_limit_fill(
        order(side), bar() if quote is None else quote,
        assumptions=FillAssumptions(max_quote_age_seconds=age),
        evaluated_at=evaluated,
    )


@pytest.mark.parametrize("side", ["BUY", "SELL"])
def test_quote_stale_at_completed_bar_rejected_despite_fresh_open(side: str):
    # At bar open: 1 second old. At modeled fill/end: 61 seconds old.
    out = simulate(age=60, side=side)
    assert out["status"] == "blocked"
    assert out["filled_quantity"] == 0
    assert out["reason_code"] == "stale_or_future_quote"
    assert out["broker_execution_allowed"] is False
    assert out["original_broker_fill_attested"] is False


def test_quote_age_exactly_at_end_of_bar_policy_boundary_is_accepted():
    out = simulate(age=61)
    assert out["status"] == "paper_simulated_partial"
    assert out["filled_quantity"] == 200
    assert out["broker_execution_allowed"] is False


def test_long_completed_bar_does_not_extend_aging_quote_validity():
    quote = bar(end_at="2026-11-06T14:05:00Z")
    out = simulate(age=120, quote=quote,
                   evaluated="2026-11-06T14:06:00Z")
    assert out["reason_code"] == "stale_or_future_quote"
    assert out["filled_quantity"] == 0


def test_later_replay_does_not_false_age_quote_after_modeled_bar_end():
    # Execution is at bar end, not when the later research replay runs.
    out = simulate(age=61, evaluated="2026-11-06T15:00:00Z")
    assert out["status"] == "paper_simulated_partial"


def test_quote_must_still_strictly_predate_bar_start():
    out = simulate(age=120, quote=bar(quote_asof="2026-11-06T14:01:00Z"))
    assert out["reason_code"] == "stale_or_future_quote"


def test_one_second_tighter_policy_blocks_without_mutating_source():
    quote = bar()
    original = deepcopy(quote)
    assert simulate(age=60, quote=quote)["status"] == "blocked"
    assert simulate(age=61, quote=quote)["status"] == "paper_simulated_partial"
    assert quote == original


def test_equivalent_offset_aware_quote_respects_completed_bar_boundary():
    quote = bar(quote_asof="2026-11-06T10:00:59-04:00")
    assert simulate(age=61, quote=quote)["status"] == "paper_simulated_partial"


def test_quote_at_bar_end_cannot_masquerade_as_prebar_quote():
    quote = bar(quote_asof="2026-11-06T14:02:00Z")
    assert simulate(age=120, quote=quote)["status"] == "blocked"


def test_increased_volume_cannot_override_quote_freshness():
    quote = bar(volume=99999999.0)
    out = simulate(age=60, quote=quote)
    assert out["status"] == "blocked"
    assert out["broker_execution_allowed"] is False
