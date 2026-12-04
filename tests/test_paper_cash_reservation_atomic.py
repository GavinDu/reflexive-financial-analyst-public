"""Base-currency CASH is not a security lot or executable paper order.

Offline modeled transitions only, no broker/native engine and no real fills.
"""
import copy

import pytest

from reflexive.research.paper_event_ledger import (
    PaperLedgerPolicy,
    PaperOrder,
    PaperTransition,
    order_plan_sha256,
    replay_paper_events,
)


def order(symbol="SPY", side="SELL"):
    return PaperOrder(order_id="O1", symbol=symbol, side=side,
                      quantity=1.0, limit_price=100.0)


def replay(orders, *, shares=None, cash=100.0, transitions=None):
    policy = PaperLedgerPolicy(
        decision_asof="2026-11-18T10:00:00Z",
        replay_asof="2026-11-18T10:01:00Z",
        order_plan_sha256=order_plan_sha256(orders),
        minimum_cash_usd=0.0, max_modeled_fee_bps=10.0,
        max_quote_age_seconds=60,
    )
    return replay_paper_events(
        orders=orders, transitions=transitions or [],
        initial_cash_usd=cash, initial_shares=shares or {}, policy=policy)


def lifecycle(*, quote_at="2026-11-18T10:00:02Z"):
    times = ["2026-11-18T10:00:01Z", "2026-11-18T10:00:02Z",
             "2026-11-18T10:00:03Z"]
    events = []
    for i, (kind, time) in enumerate(zip(["SUBMIT", "ACK", "FILL"], times), 1):
        is_fill = kind == "FILL"
        events.append(PaperTransition(
            event_id=f"E{i}", order_id="O1", sequence=i, kind=kind,
            occurred_at=time, known_at=time,
            fill_quantity=1.0 if is_fill else 0.0,
            fill_price=100.0 if is_fill else 0.0,
            fee_usd=0.0, quote_at=quote_at if is_fill else None,
        ))
    return events


@pytest.mark.parametrize("base", ["CASH", "cash", "Cash"])
def test_reserved_base_currency_cannot_be_created_as_paper_order(base):
    with pytest.raises(ValueError, match="CASH|base currency"):
        order(base)


def test_original_base_currency_sell_cannot_mint_model_cash():
    # Original code accepted one 'CASH' owned share *and* a separate USD balance,
    # then sold that pseudo-share to credit USD a second time.
    from reflexive.research.paper_event_ledger import PaperOrder as Order
    # model_construct intentionally circumvents field-level validation to
    # verify the replay boundary is an independent source policy.
    forgery = Order.model_construct(order_id="O1", symbol="CASH", side="SELL",
                                    quantity=1.0, limit_price=100.0)
    with pytest.raises(ValueError, match="CASH|base currency"):
        replay([forgery], shares={"CASH": 1.0}, transitions=lifecycle())


@pytest.mark.parametrize("base", ["CASH", "cash", "Cash"])
def test_placeholder_cash_holdings_not_counted_as_security_shares(base):
    normal = order("SPY", "BUY")
    with pytest.raises(ValueError, match="CASH|base currency"):
        replay([normal], shares={base: 0.0}, cash=200.0)


def test_valid_security_sell_still_conserves_shares_and_modeled_cash():
    initial = {"SPY": 1.0}
    unchanged = copy.deepcopy(initial)
    result = replay([order("SPY", "SELL")], shares=initial, cash=100.0,
                    transitions=lifecycle())
    assert result["cash_total_usd"] == pytest.approx(200.0)
    assert result["owned_shares"]["SPY"] == pytest.approx(0.0)
    assert initial == unchanged
    assert result["broker_execution_allowed"] is False
    assert result["fills_are_synthetic_model_only"] is True


def test_valid_security_buy_remains_funded():
    result = replay([order("SPY", "BUY")], cash=200.0,
                    transitions=lifecycle())
    assert result["cash_total_usd"] == pytest.approx(100.0)
    assert result["owned_shares"]["SPY"] == pytest.approx(1.0)
    assert result["cash_uncommitted_usd"] == pytest.approx(100.0)
    assert result["new_risk_authorized"] is False


def test_non_cash_incomplete_order_remains_reserved_without_fill():
    events = lifecycle()[:1]
    result = replay([order("SPY", "BUY")], cash=200.0,
                    transitions=events)
    assert result["cash_reserved_usd"] == pytest.approx(100.1)
    assert result["cash_total_usd"] == pytest.approx(200.0)
    assert not result["fills"]


def test_unvalidated_model_copy_cannot_bypass_paper_replay_symbol_gate():
    # Pydantic model_copy(update=...) does not rerun field validators.
    forged = order("SPY", "SELL").model_copy(update={"symbol": "CASH"})
    assert forged.symbol == "CASH"
    with pytest.raises(ValueError, match="CASH|base currency"):
        replay([forged], shares={"SPY": 1.0})


@pytest.mark.parametrize("quote_at", [
    "2026-11-18T10:00:03Z",  # same time as fill: ordering is not witnessed
    "2026-11-18T10:00:04Z",  # future quote
    "2026-11-18T09:59:02Z",  # older than the 60-second freshness limit
])
@pytest.mark.parametrize("side", ["BUY", "SELL"])
def test_cash_conservation_does_not_override_strict_quote_clock(quote_at, side):
    with pytest.raises(ValueError, match="stale or future execution quote"):
        replay([order("SPY", side)], shares={"SPY": 1.0}, cash=200.0,
               transitions=lifecycle(quote_at=quote_at))
