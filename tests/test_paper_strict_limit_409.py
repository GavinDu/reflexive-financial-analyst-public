"""A paper limit order cannot execute at a worse price, regardless of scale.

The source is modeled, not a venue/broker fill receipt.
"""
from __future__ import annotations

import pytest

from reflexive.research.paper_event_ledger import (
    PaperLedgerPolicy,
    PaperOrder,
    PaperTransition,
    order_plan_sha256,
    replay_paper_events,
)


def run(*, side: str, limit: float, execution: float, quantity: float = 1.0):
    o = PaperOrder(order_id='strict-limit', symbol='GLD', side=side,
                   quantity=quantity, limit_price=limit)
    p = PaperLedgerPolicy(
        decision_asof='2026-11-18T14:00:00Z',
        replay_asof='2026-11-18T14:05:00Z',
        order_plan_sha256=order_plan_sha256([o]),
        minimum_cash_usd=0.0, max_modeled_fee_bps=0.0,
        max_quote_age_seconds=60,
    )
    stamps = ['2026-11-18T14:00:01Z', '2026-11-18T14:00:02Z',
              '2026-11-18T14:00:03Z']
    events = [
        PaperTransition(event_id=f's-{i}', order_id=o.order_id,
            sequence=i, kind=kind, occurred_at=stamp, known_at=stamp,
            fill_quantity=quantity if i == 3 else 0.0,
            fill_price=execution if i == 3 else 0.0,
            quote_at=stamps[1] if i == 3 else None)
        for i,(kind,stamp) in enumerate(zip(('SUBMIT','ACK','FILL'),stamps,strict=True), 1)
    ]
    return replay_paper_events(orders=[o], transitions=events, policy=p,
         initial_cash_usd=2e9 if side=='BUY' else 100.0,
         initial_shares={'GLD':quantity} if side=='SELL' else {})


@pytest.mark.parametrize('side,limit,execution', [
    ('BUY',1.0,1.0000000005),
    ('SELL',1.0,0.9999999995),
    ('BUY',1e-8,1.05e-8),
    ('SELL',1e-8,0.95e-8),
    ('BUY',1e-12,5e-10),
    ('SELL',1e-12,0.5e-12),
])
def test_worse_fill_even_below_absolute_epsilon_fails_closed(side,limit,execution):
    with pytest.raises(ValueError, match='violates submitted limit'):
        run(side=side,limit=limit,execution=execution)


def test_large_quantity_magnifies_legacy_epsilon_price_violation():
    with pytest.raises(ValueError, match='violates submitted limit'):
        run(side='BUY',limit=1.0,execution=1.0000000005,quantity=1e9)


@pytest.mark.parametrize('side,limit,execution', [
    ('BUY',1.0,1.0),('SELL',1.0,1.0),
    ('BUY',1.0,0.9),('SELL',1.0,1.1),
    ('BUY',1e-8,1e-8),('SELL',1e-8,1e-8),
])
def test_equal_or_favorable_fill_still_valid(side,limit,execution):
    out=run(side=side,limit=limit,execution=execution)
    assert out['orders']['strict-limit']['status']=='FILLED'
    assert out['broker_execution_allowed'] is False
    assert len(out['fills']) == 1


def test_strict_limit_check_is_deterministic_and_never_authorizes_execution():
    a=run(side='BUY',limit=2.0,execution=1.9)
    b=run(side='BUY',limit=2.0,execution=1.9)
    assert a==b
    assert a['source_sha256']==b['source_sha256']
    assert a['broker_execution_allowed'] is False
    assert a['new_risk_authorized'] is False
