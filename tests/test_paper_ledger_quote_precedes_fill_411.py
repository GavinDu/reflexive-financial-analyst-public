"""Offline modeled FILL needs a quote strictly prior to its execution instant."""
from __future__ import annotations

import pytest

from reflexive.research.paper_event_ledger import (
    PaperLedgerPolicy,
    PaperOrder,
    PaperTransition,
    order_plan_sha256,
    replay_paper_events,
)


def scenario(*, quote: str, side: str = 'BUY'):
    order = PaperOrder(order_id='quote-clock', symbol='GLD', side=side,
                       quantity=5.0, limit_price=100.0)
    policy = PaperLedgerPolicy(decision_asof='2026-11-18T14:00:00Z',
        replay_asof='2026-11-18T14:05:00Z',
        order_plan_sha256=order_plan_sha256([order]),
        minimum_cash_usd=0.0, max_modeled_fee_bps=0.0,
        max_quote_age_seconds=120)
    stamps=['2026-11-18T14:00:01Z','2026-11-18T14:00:02Z',
            '2026-11-18T14:00:03Z']
    events=[PaperTransition(event_id=f'e{i}',order_id=order.order_id,
            sequence=i,kind=kind,occurred_at=ts,known_at=ts,
            fill_quantity=5.0 if i==3 else 0.0,
            fill_price=100.0 if i==3 else 0.0,
            quote_at=quote if i==3 else None)
        for i,(kind,ts) in enumerate(zip(('SUBMIT','ACK','FILL'),stamps,strict=True),1)]
    return replay_paper_events(orders=[order],transitions=events,
        initial_cash_usd=1000.0 if side=='BUY' else 10.0,
        initial_shares={} if side=='BUY' else {'GLD':5.0}, policy=policy)


@pytest.mark.parametrize('quote', [
    '2026-11-18T14:00:03Z',
    '2026-11-18T09:00:03-05:00',
    '2026-11-18T14:00:03.000000+00:00',
])
@pytest.mark.parametrize('side',['BUY','SELL'])
def test_quote_at_same_instant_as_fill_is_not_proven_pretrade(side,quote):
    with pytest.raises(ValueError, match='stale or future execution quote'):
        scenario(quote=quote,side=side)


@pytest.mark.parametrize('quote', [
    '2026-11-18T14:00:03.000001Z',
    '2026-11-18T14:00:04Z',
    '2026-11-18T13:57:59Z',
])
def test_future_or_stale_quotes_still_fail(quote):
    with pytest.raises(ValueError, match='stale or future execution quote'):
        scenario(quote=quote)


def test_one_microsecond_pretrade_quote_can_be_used_as_modeled_source():
    out=scenario(quote='2026-11-18T14:00:02.999999Z')
    assert out['orders']['quote-clock']['status']=='FILLED'
    assert out['broker_execution_allowed'] is False


def test_normal_earlier_quote_deterministically_replays_without_authority():
    one=scenario(quote='2026-11-18T14:00:02Z')
    two=scenario(quote='2026-11-18T09:00:02-05:00')
    assert one['cash_total_usd'] == two['cash_total_usd']
    assert one['owned_shares'] == two['owned_shares']
    assert one['broker_execution_allowed'] is False
