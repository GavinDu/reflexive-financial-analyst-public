"""A modeled BUY reserves the actual possible rounded fee, not only raw bps."""
from __future__ import annotations

import pytest

from reflexive.research.paper_event_ledger import (
    PaperLedgerPolicy,
    PaperOrder,
    PaperTransition,
    order_plan_sha256,
    replay_paper_events,
)


def replay(*, cash: float, bps: float, orders: int=1, fill: bool=False):
    os=[PaperOrder(order_id=f'buy{i}',symbol='GLD',side='BUY',
         quantity=5e-9,limit_price=1.0) for i in range(orders)]
    policy=PaperLedgerPolicy(decision_asof='2026-11-18T14:00:00Z',
        replay_asof='2026-11-18T14:05:00Z',
        order_plan_sha256=order_plan_sha256(os),
        minimum_cash_usd=0.0,max_modeled_fee_bps=bps,
        max_quote_age_seconds=60)
    events=[]
    for i in range(orders):
        ts=f'2026-11-18T14:00:{i+1:02d}Z'
        events.append(PaperTransition(event_id=f's{i}',order_id=f'buy{i}',
            sequence=1,kind='SUBMIT',occurred_at=ts,known_at=ts))
    if fill:
        assert orders==1
        events.extend([
            PaperTransition(event_id='ack',order_id='buy0',sequence=2,
                 kind='ACK',occurred_at='2026-11-18T14:00:10Z',
                 known_at='2026-11-18T14:00:10Z'),
            PaperTransition(event_id='fill',order_id='buy0',sequence=3,
                 kind='FILL',occurred_at='2026-11-18T14:00:11Z',
                 known_at='2026-11-18T14:00:11Z',
                 quote_at='2026-11-18T14:00:10Z',
                 fill_quantity=5e-9,fill_price=1.0,
                 fee_usd=1e-8 if bps else 0.0),
        ])
    return replay_paper_events(orders=os,transitions=events,
        policy=policy,initial_cash_usd=cash,initial_shares={})


@pytest.mark.parametrize('cash',[5.5e-9,6e-9,1.0e-8])
def test_underfunded_rounded_buy_fee_is_denied_at_submission(cash):
    # 5e-9 gross + ceil(5e-10 modeled fee, 1e-8 tick) = 1.5e-8
    with pytest.raises(ValueError,match='insufficient uncommitted cash'):
        replay(cash=cash,bps=1000.0)


def test_funded_exact_rounded_fee_reserves_full_possible_cost():
    out=replay(cash=1.5e-8,bps=1000.0)
    assert out['cash_reserved_usd']==pytest.approx(1.5e-8)
    assert out['cash_uncommitted_usd']==0.0
    assert out['broker_execution_allowed'] is False


def test_full_fill_with_exact_rounded_fee_reconciles_no_overdraft():
    out=replay(cash=1.5e-8,bps=1000.0,fill=True)
    assert out['cash_total_usd']==0.0
    assert out['owned_shares']['GLD']==5e-9
    assert out['modeled_total_fees_usd']==pytest.approx(1e-8)
    assert not out['broker_execution_allowed']


def test_two_buys_may_not_reuse_same_fee_rounding_budget():
    with pytest.raises(ValueError,match='insufficient uncommitted cash'):
        replay(cash=2e-8,bps=1000.0,orders=2)


def test_two_buys_with_exact_reservations_can_both_submit():
    out=replay(cash=3e-8,bps=1000.0,orders=2)
    assert out['cash_reserved_usd']==pytest.approx(3e-8)
    assert out['cash_uncommitted_usd']==pytest.approx(0.0)


def test_zero_fee_policy_preserves_exact_unrounded_funding():
    out=replay(cash=5e-9,bps=0)
    assert out['cash_reserved_usd']==5e-9
    assert out['cash_uncommitted_usd']==0.0
    assert out['broker_execution_allowed'] is False
