"""No microscopic funding deficit may pass a modeled paper cash gate."""
from __future__ import annotations

import pytest

from reflexive.research.paper_event_ledger import (
    PaperLedgerPolicy,
    PaperOrder,
    PaperTransition,
    order_plan_sha256,
    replay_paper_events,
)


def case(*, quantity=5e-9, cash=0.0, minimum=0.0, complete=False, price=1.0):
    order = PaperOrder(order_id="microbuy", symbol="GLD", side="BUY",
                       quantity=quantity, limit_price=price)
    policy = PaperLedgerPolicy(
        decision_asof="2026-11-18T14:00:00Z",
        replay_asof="2026-11-18T14:05:00Z",
        order_plan_sha256=order_plan_sha256([order]),
        minimum_cash_usd=minimum, max_modeled_fee_bps=0.0,
        max_quote_age_seconds=120,
    )
    ev = [PaperTransition(event_id="e1",order_id=order.order_id,
        sequence=1,kind="SUBMIT",occurred_at="2026-11-18T14:00:01Z",
        known_at="2026-11-18T14:00:01Z")]
    if complete:
        ev.extend([
            PaperTransition(event_id="e2",order_id=order.order_id,
                sequence=2,kind="ACK",occurred_at="2026-11-18T14:00:02Z",
                known_at="2026-11-18T14:00:02Z"),
            PaperTransition(event_id="e3",order_id=order.order_id,
                sequence=3,kind="FILL",occurred_at="2026-11-18T14:00:03Z",
                known_at="2026-11-18T14:00:03Z",quote_at="2026-11-18T14:00:02Z",
                fill_quantity=quantity,fill_price=price),
        ])
    return replay_paper_events(orders=[order],transitions=ev,
        policy=policy,initial_cash_usd=cash,initial_shares={})


@pytest.mark.parametrize('complete',[False,True])
@pytest.mark.parametrize('qty',[5e-9,1e-10,1e-12])
def test_micro_buy_cannot_pass_without_cash(qty,complete):
    with pytest.raises(ValueError,match='cash|unfunded'):
        case(quantity=qty,complete=complete)


def test_valid_exact_micro_buy_cash_can_fund():
    got=case(cash=5e-9,complete=True)
    assert got['cash_total_usd']==0.0
    assert got['cash_uncommitted_usd']==0.0
    assert got['owned_shares']['GLD']==5e-9
    assert not got['broker_execution_allowed']


def test_epsilon_does_not_relax_positive_cash_floor():
    with pytest.raises(ValueError,match='cash|unfunded'):
        case(cash=100.0,minimum=100.0,quantity=5e-9)


def test_sufficient_cash_and_reservation_remains_modeled():
    got=case(quantity=0.1,cash=10.0,complete=True,price=1.0)
    assert got['cash_total_usd']==pytest.approx(9.9)
    assert got['owned_shares']['GLD']==pytest.approx(.1)
    assert got['broker_execution_allowed'] is False


def test_subnormal_price_times_quantity_cannot_underflow_away_obligation():
    smallest = float.fromhex("0x0.0000000000001p-1022")
    assert smallest > 0
    with pytest.raises(ValueError, match='cash|unfunded'):
        case(quantity=smallest,price=smallest,cash=0.0)


def test_high_cash_floor_does_not_round_tiny_reservation_to_zero():
    smallest = float.fromhex("0x0.0000000000001p-1022")
    with pytest.raises(ValueError, match='cash|unfunded'):
        case(quantity=smallest,price=smallest,cash=1e15,minimum=1e15)


def test_model_cash_precision_does_not_leak_to_callers():
    from decimal import getcontext, localcontext

    baseline = getcontext().prec
    with localcontext() as ctx:
        ctx.prec = 6
        small = float.fromhex("0x0.0000000000001p-1022")
        with pytest.raises(ValueError, match='cash|unfunded'):
            case(quantity=small,price=small,cash=1e15,minimum=1e15)
        assert getcontext().prec == 6
        got = case(quantity=5e-9,cash=5e-9,complete=True)
        assert got['cash_uncommitted_usd'] == 0
        assert getcontext().prec == 6
    assert getcontext().prec == baseline
