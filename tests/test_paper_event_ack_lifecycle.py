"""P53: event requests never release cash or inventory before ACK."""
import pytest

from reflexive.research.paper_event_ledger import PaperEvent, replay_events


def ev(event_id, order_id, kind, qty=0, px=0, fee=0, sym="", side="",
       request_id=""):
    return PaperEvent(event_id, order_id, kind, qty, px, fee, sym, side,
                      request_id)


def test_cancel_request_preserves_pending_inventory_and_free_cash():
    events = [
        ev("a", "buy", "SUBMIT", 10, 10, sym="SPY", side="BUY"),
        ev("b", "buy", "CANCEL_REQUEST"),
    ]
    result = replay_events(initial_cash=100, initial_positions={}, events=events)
    assert result["orders"]["buy"]["status"] == "OPEN"
    assert result["orders"]["buy"]["remaining"] == 10
    assert result["pending_request_count"] == 1
    assert result["execution_state_resolved"] is False
    assert result["exchange_acknowledgements_attested"] is False
    with pytest.raises(ValueError, match="pending buy reservations"):
        replay_events(initial_cash=100, initial_positions={}, events=events + [
            ev("c", "another", "SUBMIT", 1, 10, sym="GLD", side="BUY"),
        ])
    acked = replay_events(initial_cash=100, initial_positions={}, events=events + [
        ev("c", "buy", "CANCEL_ACK", request_id="b"),
        ev("d", "another", "SUBMIT", 10, 10, sym="GLD", side="BUY"),
    ])
    assert acked["orders"]["buy"]["status"] == "CANCELED"
    assert acked["pending_request_count"] == 0
    assert acked["execution_state_resolved"] is True
    assert acked["broker_execution_allowed"] is False


def test_sell_cancel_pending_does_not_release_shares():
    events = [
        ev("a", "sell", "SUBMIT", 10, 9, sym="GLD", side="SELL"),
        ev("b", "sell", "CANCEL_REQUEST"),
    ]
    with pytest.raises(ValueError, match="pending sells exceed inventory"):
        replay_events(initial_cash=0, initial_positions={"GLD": 10},
                      events=events + [
            ev("c", "second", "SUBMIT", 1, 9, sym="GLD", side="SELL"),
        ])
    state = replay_events(initial_cash=0, initial_positions={"GLD": 10},
                          events=events + [
        ev("c", "sell", "CANCEL_ACK", request_id="b"),
        ev("d", "second", "SUBMIT", 10, 10, sym="GLD", side="SELL"),
    ])
    assert state["orders"]["second"]["status"] == "OPEN"


def test_inflight_fill_during_cancel_request_and_late_cancel_ack():
    result = replay_events(initial_cash=100, initial_positions={}, events=[
        ev("s", "a", "SUBMIT", 5, 10, sym="SPY", side="BUY"),
        ev("q", "a", "CANCEL_REQUEST"),
        ev("f", "a", "FILL", 2, 9, fee=1),
        ev("ack", "a", "CANCEL_ACK", request_id="q"),
        ev("next", "b", "SUBMIT", 8, 10, sym="GLD", side="BUY"),
    ])
    assert result["positions"]["SPY"] == 2
    assert result["cash"] == 81
    assert result["orders"]["a"]["status"] == "CANCELED"
    assert result["orders"]["a"]["remaining"] == 3
    with pytest.raises(ValueError, match="invalid fill"):
        replay_events(initial_cash=100, initial_positions={}, events=[
            ev("s", "a", "SUBMIT", 5, 10, sym="SPY", side="BUY"),
            ev("q", "a", "CANCEL_REQUEST"),
            ev("ack", "a", "CANCEL_ACK", request_id="q"),
            ev("late", "a", "FILL", 1, 9),
        ])


def test_replace_request_does_not_release_cash_until_confirmed():
    base = [
        ev("s", "a", "SUBMIT", 5, 10, sym="SPY", side="BUY"),
        ev("req", "a", "REPLACE_REQUEST", 2, 9),
    ]
    pending = replay_events(initial_cash=50, initial_positions={}, events=base)
    assert pending["orders"]["a"]["remaining"] == 5
    assert pending["orders"]["a"]["limit"] == 10
    with pytest.raises(ValueError, match="pending buy reservations"):
        replay_events(initial_cash=50, initial_positions={}, events=base + [
            ev("next", "b", "SUBMIT", 1, 10, sym="GLD", side="BUY"),
        ])
    released = replay_events(initial_cash=50, initial_positions={},
                             events=base + [
        ev("ack", "a", "REPLACE_ACK", request_id="req"),
        ev("next", "b", "SUBMIT", 3, 10, sym="GLD", side="BUY"),
    ])
    assert released["orders"]["a"]["remaining"] == 2
    assert released["orders"]["a"]["limit"] == 9


def test_inflight_replace_fill_does_not_resurrect_quantity():
    result = replay_events(initial_cash=100, initial_positions={}, events=[
        ev("s", "a", "SUBMIT", 6, 10, sym="SPY", side="BUY"),
        ev("req", "a", "REPLACE_REQUEST", 5, 9),
        ev("f", "a", "FILL", 3, 10),
        ev("ack", "a", "REPLACE_ACK", request_id="req"),
    ])
    assert result["orders"]["a"]["remaining"] == 3
    assert result["orders"]["a"]["limit"] == 9
    assert result["cash"] == 70
    assert result["positions"]["SPY"] == 3


@pytest.mark.parametrize("kind", ["CANCEL", "REPLACE"])
def test_rejected_request_preserves_original_reservation(kind):
    req = (ev("q", "a", "CANCEL_REQUEST") if kind == "CANCEL"
           else ev("q", "a", "REPLACE_REQUEST", 2, 9))
    result = replay_events(initial_cash=50, initial_positions={}, events=[
        ev("s", "a", "SUBMIT", 5, 10, sym="SPY", side="BUY"),
        req,
        ev("no", "a", kind + "_REJECT", request_id="q"),
    ])
    assert result["orders"]["a"]["status"] == "OPEN"
    assert result["orders"]["a"]["remaining"] == 5
    assert result["orders"]["a"]["limit"] == 10
    assert result["execution_state_resolved"] is True
    with pytest.raises(ValueError, match="pending buy reservations"):
        replay_events(initial_cash=50, initial_positions={}, events=[
            ev("s", "a", "SUBMIT", 5, 10, sym="SPY", side="BUY"),
            req, ev("no", "a", kind + "_REJECT", request_id="q"),
            ev("next", "b", "SUBMIT", 1, 10, sym="GLD", side="BUY"),
        ])


@pytest.mark.parametrize("invalid", [
    ev("x", "a", "CANCEL_ACK", request_id="bad"),
    ev("x", "a", "CANCEL_ACK"),
    ev("x", "a", "CANCEL_ACK", 1, request_id="q"),
    ev("x", "a", "REPLACE_ACK", request_id="q"),
    ev("x", "a", "CANCEL_REJECT", request_id="not-q"),
])
def test_wrong_or_invalid_ack_cannot_release_order(invalid):
    with pytest.raises(ValueError, match="acknowledgement"):
        replay_events(initial_cash=100, initial_positions={}, events=[
            ev("s", "a", "SUBMIT", 5, 10, sym="SPY", side="BUY"),
            ev("q", "a", "CANCEL_REQUEST"),
            invalid,
        ])


def test_pending_request_blocks_legacy_implicit_cancel_or_replace():
    for tail in (ev("c", "a", "CANCEL"),
                 ev("r", "a", "REPLACE", 2, 9),
                 ev("req2", "a", "CANCEL_REQUEST")):
        with pytest.raises(ValueError):
            replay_events(initial_cash=100, initial_positions={}, events=[
                ev("s", "a", "SUBMIT", 5, 10, sym="SPY", side="BUY"),
                ev("q", "a", "CANCEL_REQUEST"), tail,
            ])


def test_cancel_ack_race_after_complete_fill_never_resurrects_order():
    result = replay_events(initial_cash=100, initial_positions={}, events=[
        ev("s", "a", "SUBMIT", 5, 10, sym="SPY", side="BUY"),
        ev("q", "a", "CANCEL_REQUEST"),
        ev("f", "a", "FILL", 5, 9),
        ev("ack", "a", "CANCEL_ACK", request_id="q"),
    ])
    assert result["orders"]["a"]["status"] == "FILLED"
    assert result["positions"]["SPY"] == 5
    assert result["execution_state_resolved"] is True
