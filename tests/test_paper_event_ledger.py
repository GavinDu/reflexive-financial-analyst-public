import pytest
from reflexive.research.paper_event_ledger import PaperEvent, replay_events


def e(i, oid, kind, qty=0, price=0, fee=0, symbol="", side=""):
    return PaperEvent(i, oid, kind, qty, price, fee, symbol, side)


def test_partial_fill_cancel_and_cash_conservation():
    result = replay_events(initial_cash=100, initial_positions={}, events=[
        e("1", "a", "SUBMIT", 5, 10, symbol="GLD", side="BUY"),
        e("2", "a", "FILL", 2, 9, 1),
        e("3", "a", "CANCEL")])
    assert result["cash"] == 81
    assert result["positions"]["GLD"] == 2
    assert result["orders"]["a"]["status"] == "CANCELED"
    assert result["paper_execution_authorized"] is False


@pytest.mark.parametrize("events", [
    [e("1", "a", "SUBMIT", 11, 10, symbol="GLD", side="BUY")],
    [e("1", "a", "SUBMIT", 5, 10, symbol="GLD", side="BUY"),
     e("2", "a", "FILL", 6, 10)],
    [e("1", "a", "SUBMIT", 5, 10, symbol="GLD", side="BUY"),
     e("1", "a", "CANCEL")],
    [e("1", "a", "SUBMIT", 5, 10, symbol="GLD", side="SELL")],
])
def test_overcommit_overfill_duplicates_and_short_rejected(events):
    with pytest.raises(ValueError):
        replay_events(initial_cash=100, initial_positions={}, events=events)
