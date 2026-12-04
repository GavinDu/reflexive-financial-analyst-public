"""P21 numeric adversary: small lots, overflow and untrusted event types."""
import math

import pytest

from reflexive.research.paper_event_ledger import PaperEvent, replay_events
from reflexive.research.paper_fill_replay import PaperFill, replay_paper_fills


def event(i, order, kind, q=0, p=0, fee=0, symbol="", side=""):
    return PaperEvent(i, order, kind, q, p, fee, symbol, side)


@pytest.mark.parametrize("q", [1e-12, 1e-10, 5e-10])
def test_tiny_buy_must_not_allow_negative_cash(q):
    with pytest.raises(ValueError, match="pending buy reservations|insufficient cash"):
        replay_events(initial_cash=0, initial_positions={}, events=[
            event("a", "a", "SUBMIT", q, 1, symbol="GLD", side="BUY")])
    with pytest.raises(ValueError, match="paper cash exceeded"):
        replay_paper_fills(cash=0, holdings={}, fills=[
            PaperFill("x", "GLD", "BUY", q, 1, 0)])


def test_tiny_sell_must_not_allow_negative_stock():
    with pytest.raises(ValueError, match="pending sells exceed inventory"):
        replay_events(initial_cash=0, initial_positions={"GLD": 0.}, events=[
            event("a", "a", "SUBMIT", 5e-10, 1, symbol="GLD", side="SELL")])
    with pytest.raises(ValueError, match="paper sell inventory exceeded"):
        replay_paper_fills(cash=0, holdings={"GLD": 0.}, fills=[
            PaperFill("x", "GLD", "SELL", 5e-10, 1, 0)])


def test_partial_fill_must_preserve_fractional_remaining_not_mark_complete():
    result = replay_events(initial_cash=1, initial_positions={}, events=[
        event("s", "o", "SUBMIT", 2e-9, 1, symbol="GLD", side="BUY"),
        event("f", "o", "FILL", 1.5e-9, 1)])
    assert result["orders"]["o"]["status"] == "OPEN"
    assert math.isclose(result["orders"]["o"]["remaining"], 5e-10, rel_tol=1e-12)


def test_sell_proceeds_cash_overflow_blocked():
    with pytest.raises(ValueError, match="overflow"):
        replay_events(initial_cash=1e308, initial_positions={"GLD": 2.}, events=[
            event("s", "o", "SUBMIT", 1, 1e308, symbol="GLD", side="SELL"),
            event("f", "o", "FILL", 1, 1e308)])
    with pytest.raises(ValueError, match="nonfinite"):
        replay_paper_fills(cash=1e308, holdings={"GLD": 1}, fills=[
            PaperFill("f", "GLD", "SELL", 1, 1e308, 0)])


def test_buy_fee_overdraw_and_position_overflow_blocked():
    with pytest.raises(ValueError, match="insufficient cash"):
        replay_events(initial_cash=1, initial_positions={}, events=[
            event("s", "o", "SUBMIT", 1, 1, symbol="GLD", side="BUY"),
            event("f", "o", "FILL", 1, 1, 1e-10)])
    with pytest.raises(ValueError, match="overflow"):
        replay_events(initial_cash=1e308, initial_positions={"GLD": 1e308}, events=[
            event("s", "o", "SUBMIT", 1e308, 1, symbol="GLD", side="BUY"),
            event("f", "o", "FILL", 1e308, 1)])
    with pytest.raises(ValueError, match="nonfinite"):
        replay_paper_fills(cash=1e308, holdings={"GLD": 1e308}, fills=[
            PaperFill("f", "GLD", "BUY", 1e308, 1, 0)])


@pytest.mark.parametrize("malformed", [True, float('nan'), float('inf'), 10**400])
def test_invalid_numeric_inputs_fail_closed_without_raw_overflow(malformed):
    with pytest.raises(ValueError):
        replay_events(initial_cash=malformed, initial_positions={}, events=[])
    with pytest.raises((TypeError, ValueError)):
        replay_paper_fills(cash=malformed, holdings={}, fills=[])


def test_forged_fill_identity_rejected():
    with pytest.raises(ValueError, match="identity"):
        replay_events(initial_cash=100, initial_positions={}, events=[
            event("s", "o", "SUBMIT", 1, 10, symbol="GLD", side="BUY"),
            event("f", "o", "FILL", 1, 10, symbol="BTC", side="BUY")])


def test_aggregate_buy_reservations_overflow_fail_closed():
    with pytest.raises(ValueError, match="overflow"):
        replay_events(initial_cash=1e308, initial_positions={}, events=[
            event("s1", "o1", "SUBMIT", 1e308, 1, symbol="A", side="BUY"),
            event("s2", "o2", "SUBMIT", 1e308, 1, symbol="B", side="BUY")])


def test_subnormal_notional_cannot_mint_free_shares():
    with pytest.raises(ValueError, match="underflow"):
        replay_events(initial_cash=1, initial_positions={}, events=[
            event("s", "o", "SUBMIT", 1e-320, 1e-320, symbol="A", side="BUY")])
    with pytest.raises(ValueError, match="underflow"):
        replay_paper_fills(cash=1, holdings={}, fills=[
            PaperFill("f", "A", "BUY", 1e-320, 1e-320, 0)])
