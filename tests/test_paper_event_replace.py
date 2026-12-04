"""P52: deny-only modeled partial-fill and cancel/replace reservations."""
import pytest

from reflexive.research.paper_event_ledger import PaperEvent, replay_events


def e(i, oid, kind, qty=0.0, price=0.0, fee=0.0, symbol="", side=""):
    return PaperEvent(i, oid, kind, qty, price, fee, symbol, side)


def test_buy_replacement_after_partial_fill_is_exactly_funded_and_idempotent():
    events = [
        e("s", "O-1", "SUBMIT", 5, 10, symbol="GLD", side="BUY"),
        e("f1", "O-1", "FILL", 2, 9, fee=1),
        e("r1", "O-1", "REPLACE", 2, 9),
        e("f2", "O-1", "FILL", 2, 8, fee=0.5),
    ]
    result = replay_events(initial_cash=100, initial_positions={}, events=events)
    assert result["cash"] == pytest.approx(64.5)
    assert result["positions"]["GLD"] == 4
    assert result["orders"]["O-1"]["remaining"] == 0
    assert result["orders"]["O-1"]["status"] == "FILLED"
    assert result["paper_execution_authorized"] is False
    assert result["broker_execution_allowed"] is False
    with pytest.raises(ValueError, match="duplicate event ID"):
        replay_events(initial_cash=100, initial_positions={},
                      events=events + [events[-1]])


def test_sell_replacement_releases_inventory_for_distinct_order():
    result = replay_events(initial_cash=0, initial_positions={"GLD": 10},
                           events=[
        e("s1", "sell-1", "SUBMIT", 9, 10, symbol="GLD", side="SELL"),
        e("r1", "sell-1", "REPLACE", 6, 11),
        e("s2", "sell-2", "SUBMIT", 4, 12, symbol="GLD", side="SELL"),
        e("f1", "sell-1", "FILL", 2, 11, fee=1),
        e("c1", "sell-1", "CANCEL"),
        e("f2", "sell-2", "FILL", 4, 12),
    ])
    assert result["cash"] == pytest.approx(69)
    assert result["positions"]["GLD"] == 4
    assert result["orders"]["sell-1"]["status"] == "CANCELED"
    assert result["orders"]["sell-2"]["status"] == "FILLED"


@pytest.mark.parametrize("replace", [
    e("r1", "buy", "REPLACE", 6, 10),  # increase outstanding quantity
    e("r1", "buy", "REPLACE", 4, 11),  # increase risk per share
    e("r1", "buy", "REPLACE", 0, 10),  # zero must be CANCEL
    e("r1", "buy", "REPLACE", 4, 10, fee=0.01),
    e("r1", "buy", "REPLACE", 4, 10, symbol="SPY"),
    e("r1", "buy", "REPLACE", 4, 10, side="SELL"),
    e("r1", "buy", "REPLACE", 4, "10"),
    e("r1", "unknown", "REPLACE", 4, 10),
])
def test_replacement_refuses_new_authority_or_malformed_fields(replace):
    with pytest.raises(ValueError):
        replay_events(initial_cash=100, initial_positions={}, events=[
            e("s", "buy", "SUBMIT", 5, 10, symbol="GLD", side="BUY"),
            replace,
        ])


def test_oversubscribed_replacement_order_refused_without_cash_borrow():
    with pytest.raises(ValueError, match="pending buy reservations"):
        replay_events(initial_cash=100, initial_positions={}, events=[
            e("a", "buy-1", "SUBMIT", 5, 10, symbol="GLD", side="BUY"),
            e("b", "buy-2", "SUBMIT", 5, 10, symbol="SPY", side="BUY"),
            e("c", "buy-1", "REPLACE", 4, 9),
            e("d", "buy-3", "SUBMIT", 2, 10, symbol="VOO", side="BUY"),
        ])
    ok = replay_events(initial_cash=100, initial_positions={}, events=[
        e("a", "buy-1", "SUBMIT", 5, 10, symbol="GLD", side="BUY"),
        e("b", "buy-2", "SUBMIT", 5, 10, symbol="SPY", side="BUY"),
        e("c", "buy-1", "REPLACE", 4, 9),
        e("d", "buy-3", "SUBMIT", 1, 10, symbol="VOO", side="BUY"),
    ])
    assert ok["orders"]["buy-3"]["remaining"] == 1
    assert ok["cash"] == 100


def test_replace_after_terminal_order_rejected():
    with pytest.raises(ValueError, match="replacement"):
        replay_events(initial_cash=100, initial_positions={}, events=[
            e("s", "buy", "SUBMIT", 5, 10, symbol="GLD", side="BUY"),
            e("c", "buy", "CANCEL"),
            e("r", "buy", "REPLACE", 1, 9),
        ])
    with pytest.raises(ValueError, match="replacement"):
        replay_events(initial_cash=100, initial_positions={}, events=[
            e("s", "buy", "SUBMIT", 1, 10, symbol="GLD", side="BUY"),
            e("f", "buy", "FILL", 1, 9),
            e("r", "buy", "REPLACE", 1, 9),
        ])


def test_sell_reprice_worse_than_original_limit_disallowed():
    with pytest.raises(ValueError, match="risk-increasing"):
        replay_events(initial_cash=0, initial_positions={"GLD": 5},
                      events=[
            e("s", "sell", "SUBMIT", 3, 10, symbol="GLD", side="SELL"),
            e("r", "sell", "REPLACE", 2, 9),
        ])
