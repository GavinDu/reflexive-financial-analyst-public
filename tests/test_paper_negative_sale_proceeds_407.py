"""A negative modeled SELL credit is a fee liability, not sale proceeds."""
from __future__ import annotations

import pytest

from reflexive.research.paper_event_ledger import (
    PaperLedgerPolicy,
    PaperOrder,
    PaperTransition,
    order_plan_sha256,
    replay_paper_events,
)


def modeled_sale(*, q=5e-9, price=1.0, fee=1e-8, bps=1000.0, delay=30, cash=100.0, known_later=True):
    order=PaperOrder(order_id='micro-sell',symbol='SPY',side='SELL',quantity=q,limit_price=price)
    policy=PaperLedgerPolicy(decision_asof='2026-11-18T14:00:00Z',
        replay_asof='2026-11-18T14:05:00Z',order_plan_sha256=order_plan_sha256([order]),
        minimum_cash_usd=0.0,max_modeled_fee_bps=bps,
        max_quote_age_seconds=60,sell_proceeds_reuse_delay_seconds=delay)
    events=[
        PaperTransition(event_id='sub',order_id=order.order_id,sequence=1,
            kind='SUBMIT',occurred_at='2026-11-18T14:00:01Z',known_at='2026-11-18T14:00:01Z'),
        PaperTransition(event_id='ack',order_id=order.order_id,sequence=2,
            kind='ACK',occurred_at='2026-11-18T14:00:02Z',known_at='2026-11-18T14:00:02Z'),
        PaperTransition(event_id='fill',order_id=order.order_id,sequence=3,
            kind='FILL',occurred_at='2026-11-18T14:00:03Z',
            known_at='2026-11-18T14:00:08Z' if known_later else '2026-11-18T14:00:03Z',
            quote_at='2026-11-18T14:00:02Z',fill_quantity=q,fill_price=price,fee_usd=fee),
    ]
    return replay_paper_events(orders=[order],transitions=events,
        initial_cash_usd=cash,initial_shares={'SPY':q},policy=policy)


@pytest.mark.parametrize('delay',[0,30,600])
@pytest.mark.parametrize('known_later',[False,True])
def test_net_negative_sale_must_not_appear_as_negative_pending_sale_cash(delay,known_later):
    with pytest.raises(ValueError,match='negative.*sale|fee liability'):
        modeled_sale(delay=delay,known_later=known_later)


def test_zero_net_sale_credit_is_finite_nonnegative_and_research_only():
    a=modeled_sale(fee=5e-9,bps=1000.,delay=30)
    assert a['cash_total_usd']==100.0
    assert a['cash_unsettled_modeled_usd']==0.0
    assert a['cash_uncommitted_usd']==100.0
    assert not a['broker_execution_allowed']


def test_positive_net_sale_proceeds_stay_pending_until_modeled_settlement():
    a=modeled_sale(q=1.,price=100.,fee=1.,bps=100.,delay=30)
    assert a['cash_total_usd']==199.0
    assert a['cash_unsettled_modeled_usd']==0.0
    assert a['cash_uncommitted_usd']==199.0
    assert not a['broker_execution_allowed']


def test_net_negative_fee_not_hidden_as_subnormal_roundoff():
    small=float.fromhex('0x0.0000000000001p-1022')
    # The modeled tick-rounded fee can exceed a subnormal sale notional.
    with pytest.raises(ValueError,match='negative.*sale|fee liability'):
        modeled_sale(q=small,price=small,fee=1e-8,bps=1000.)


def test_positive_sale_not_spendable_before_receipt_settlement_cutoff():
    result=modeled_sale(q=1.,price=100.,fee=1.,bps=100.,delay=600)
    assert result['cash_total_usd']==199.0
    assert result['cash_unsettled_modeled_usd']==99.0
    assert result['cash_uncommitted_usd']==100.0
    assert result['modeled_sale_settlement_pending_count']==1
    assert not result['broker_execution_allowed']
