"""Partial-fill, duplicate, cash and inventory fault injection."""
import pytest

from reflexive.research.paper_fill_replay import PaperFill, replay_paper_fills


def f(id, side, qty, price=10., fee=0.):
    return PaperFill(id, "GLD", side, qty, price, fee)


def test_partial_fills_account_for_cash_and_fees():
    result = replay_paper_fills(
        cash=100., holdings={}, fills=[
            f("buy-1", "BUY", 3, fee=1),
            f("buy-2", "BUY", 2, fee=1),
            f("sell-1", "SELL", 1, fee=1)])
    assert result["cash"] == 57.
    assert result["positions"]["GLD"] == 4.
    assert result["cost_provenance"] == "modeled_not_observed"
    assert result["broker_execution_allowed"] is False


@pytest.mark.parametrize("fills", [
    [f("a", "BUY", 11)],
    [f("a", "SELL", 1)],
    [f("a", "BUY", 1), f("a", "BUY", 1)],
    [f("a", "BUY", float("nan"))],
    [f("a", "BUY", 1, price=float("inf"))],
])
def test_invalid_paper_fills_blocked(fills):
    with pytest.raises(ValueError):
        replay_paper_fills(cash=100., holdings={}, fills=fills)
