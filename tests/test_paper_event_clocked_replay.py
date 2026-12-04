"""P56: opt-in clocked ACK model rejects causally impossible local logs."""
import pytest

from reflexive.research.paper_event_ledger import PaperEvent, replay_events


def time(second):
    return f"2026-11-13T19:00:{second:02d}Z"


def e(event_id, order_id, kind, second, *,
      quantity=0.0, price=0.0, fee=0.0, symbol="", side="",
      request_id="", source_event_at=None, first_received_at=None):
    return PaperEvent(
        event_id=event_id, order_id=order_id, kind=kind,
        quantity=quantity, price=price, fee=fee,
        symbol=symbol, side=side, request_id=request_id,
        source_event_at=source_event_at or time(second),
        first_received_at=first_received_at or time(second + 1),
    )


def strict(events):
    return replay_events(
        initial_cash=100, initial_positions={}, events=events,
        clocked_ack_protocol=True)


def test_order_fill_during_cancel_request_with_receive_clock():
    result = strict([
        e("s", "a", "SUBMIT", 0, quantity=5, price=10,
          symbol="SPY", side="BUY"),
        e("q", "a", "CANCEL_REQUEST", 2),
        e("f", "a", "FILL", 4, quantity=1, price=9),
        e("a", "a", "CANCEL_ACK", 6, request_id="q"),
    ])
    assert result["cash"] == 91
    assert result["positions"]["SPY"] == 1
    assert result["orders"]["a"]["status"] == "CANCELED"
    assert result["execution_state_resolved"] is True
    assert result["clocked_ack_protocol_enforced"] is True
    assert result["source_timestamp_attested"] is False
    assert result["exchange_acknowledgements_attested"] is False
    assert result["broker_execution_allowed"] is False


@pytest.mark.parametrize("bad", [
    {"source_event_at": time(5), "first_received_at": time(4)},
    {"source_event_at": "2026-11-13T19:00:04", "first_received_at": time(5)},
    {"source_event_at": time(4), "first_received_at": "2026-11-13T19:00:05"},
    {"source_event_at": "garbage", "first_received_at": time(5)},
    {"source_event_at": time(4), "first_received_at": time(1)},
])
def test_untrusted_or_inverted_clock_refuses(bad):
    with pytest.raises(ValueError, match="clock|timestamp|timezone|reordered"):
        strict([
            e("s", "a", "SUBMIT", 0, quantity=5, price=10,
              symbol="SPY", side="BUY"),
            e("q", "a", "CANCEL_REQUEST", 4, **bad),
        ])


def test_equal_first_received_clocks_have_unknown_intra_timestamp_order():
    with pytest.raises(ValueError, match="reordered"):
        strict([
            e("s", "a", "SUBMIT", 0, quantity=5, price=10,
              symbol="SPY", side="BUY"),
            e("q", "a", "CANCEL_REQUEST", 1,
              first_received_at=time(1)),
        ])


@pytest.mark.parametrize("kind", ["CANCEL", "REPLACE"])
def test_clocked_ack_path_refuses_atomic_local_shortcuts(kind):
    with pytest.raises(ValueError, match="requires explicit order acknowledgement"):
        strict([
            e("s", "a", "SUBMIT", 0, quantity=5, price=10,
              symbol="SPY", side="BUY"),
            e("op", "a", kind, 2,
              quantity=2 if kind == "REPLACE" else 0,
              price=9 if kind == "REPLACE" else 0),
        ])


def test_missing_clock_and_unscoped_claims_fail_closed():
    with pytest.raises(ValueError, match="explicit timestamp"):
        strict([PaperEvent("s", "a", "SUBMIT", 5, 10, symbol="SPY",
                           side="BUY")])
    with pytest.raises(ValueError, match="require clocked_ack_protocol"):
        replay_events(initial_cash=100, initial_positions={}, events=[
            e("s", "a", "SUBMIT", 0, quantity=5, price=10,
              symbol="SPY", side="BUY"),
        ])
    with pytest.raises(ValueError, match="must be a boolean"):
        replay_events(initial_cash=100, initial_positions={},
                      events=[], clocked_ack_protocol="true")


def test_unacknowledged_cancel_does_not_claim_settled_or_release_cash():
    result = strict([
        e("s", "a", "SUBMIT", 0, quantity=10, price=10,
          symbol="SPY", side="BUY"),
        e("q", "a", "CANCEL_REQUEST", 2),
    ])
    assert result["pending_request_count"] == 1
    assert result["execution_state_resolved"] is False
    assert result["cash"] == 100
    assert result["orders"]["a"]["remaining"] == 10
    assert result["orders"]["a"]["status"] == "OPEN"
