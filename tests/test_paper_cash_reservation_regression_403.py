"""Cross-order modeled cash invariants with exact temporal settlement."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from reflexive.research.paper_event_ledger import (
    PaperLedgerPolicy,
    PaperOrder,
    PaperTransition,
    order_plan_sha256,
    replay_paper_events,
)

BASE=datetime(2026,11,18,14,tzinfo=UTC)
def clock(s): return (BASE+timedelta(seconds=s)).isoformat()
def order(i, side='BUY', q=1.0, price=10.0, asset='GLD'):
    return PaperOrder(order_id=i,symbol=asset,side=side,quantity=q,limit_price=price)
def event(i,seq,kind,s,*,q=0.,px=0.,fee=0.,known_s=None):
    return PaperTransition(event_id=f'{i}-{seq}',order_id=i,sequence=seq,kind=kind,
        occurred_at=clock(s),known_at=clock(s if known_s is None else known_s),
        fill_quantity=q,fill_price=px,fee_usd=fee,
        quote_at=clock(s-1) if kind in ('FILL','PARTIAL_FILL') else None)
def replay(orders,events,*,cash=0.,shares=None,minimum=0.,fee=0.,delay=0):
    policy=PaperLedgerPolicy(decision_asof=clock(0),replay_asof=clock(100),
        order_plan_sha256=order_plan_sha256(orders),minimum_cash_usd=minimum,
        max_modeled_fee_bps=fee,max_quote_age_seconds=10,
        sell_proceeds_reuse_delay_seconds=delay)
    return replay_paper_events(orders=orders,transitions=events,policy=policy,
        initial_cash_usd=cash,initial_shares=shares or {})

def test_sibling_buy_reservations_deny_incorrect_use_of_same_cash():
    orders=[order('a',q=1.,price=100.),order('b',q=1.,price=100.)]
    with pytest.raises(ValueError,match='insufficient uncommitted cash'):
        replay(orders,[event('a',1,'SUBMIT',1),event('b',1,'SUBMIT',2)],cash=199.999999999)

def test_cancel_releases_reservation_without_creating_money():
    orders=[order('a',q=1.,price=100.),order('b',q=1.,price=100.)]
    out=replay(orders,[event('a',1,'SUBMIT',1),event('a',2,'CANCEL',2),event('b',1,'SUBMIT',3)],cash=100.)
    assert out['cash_reserved_usd']==100.
    assert out['cash_uncommitted_usd']==0.
    assert out['cash_total_usd']==100.

def test_exact_small_cash_reservation_does_not_mint_spare_cash():
    o=order('micro',q=1e-10,price=1.)
    out=replay([o],[event('micro',1,'SUBMIT',1)],cash=1e-10)
    assert out['cash_reserved_usd']==1e-10
    assert out['cash_uncommitted_usd']==0.0

def test_insufficient_cash_with_modeled_fee_stays_denied():
    o=order('fee',q=1e-9,price=1.)
    with pytest.raises(ValueError,match='insufficient uncommitted cash'):
        replay([o],[event('fee',1,'SUBMIT',1)],cash=1e-9,fee=100.)

def test_exact_commission_reservation_and_cash_after_fill():
    o=order('fee',q=10.,price=1.)
    out=replay([o],[event('fee',1,'SUBMIT',1),event('fee',2,'ACK',2),
        event('fee',3,'FILL',3,q=10.,px=1.,fee=.1)],cash=10.1,fee=100.)
    assert out['cash_total_usd']==0.
    assert out['cash_uncommitted_usd']==0.
    assert out['owned_shares']['GLD']==10.

def test_nonnegative_cash_when_sale_known_time_delayed():
    s=order('s','SELL',q=1.,price=100.,asset='SPY')
    b=order('b','BUY',q=1.,price=100.)
    ev=[event('s',1,'SUBMIT',1),event('s',2,'ACK',2),
        event('s',3,'FILL',3,q=1.,px=100.,known_s=8),event('b',1,'SUBMIT',9)]
    out=replay([s,b],ev,cash=0.,shares={'SPY':1.})
    assert out['cash_total_usd']==100.
    assert out['cash_reserved_usd']==100.
    assert out['cash_uncommitted_usd']==0.

def test_unsettled_sale_proceeds_never_fund_buy():
    s=order('s','SELL',q=1.,price=100.,asset='SPY')
    b=order('b','BUY',q=1.,price=100.)
    ev=[event('s',1,'SUBMIT',1),event('s',2,'ACK',2),
        event('s',3,'FILL',3,q=1.,px=100.),event('b',1,'SUBMIT',4)]
    with pytest.raises(ValueError,match='insufficient uncommitted cash'):
        replay([s,b],ev,cash=0.,shares={'SPY':1.},delay=20)

def test_micro_sale_proceeds_reconcile_without_negative_cash():
    s=order('s','SELL',q=5e-9,price=1.,asset='SPY')
    ev=[event('s',1,'SUBMIT',1),event('s',2,'ACK',2),event('s',3,'FILL',3,q=5e-9,px=1.)]
    out=replay([s],ev,cash=0.,shares={'SPY':5e-9})
    assert out['owned_shares']['SPY']==0.
    assert out['cash_total_usd']==5e-9
    assert out['cash_uncommitted_usd']==5e-9

def test_digest_replay_is_deterministic():
    o=order('d',q=1.,price=10.)
    e=[event('d',1,'SUBMIT',1),event('d',2,'ACK',2),event('d',3,'FILL',3,q=1.,px=9.)]
    a=replay([o],e,cash=10.); b=replay([o],e,cash=10.)
    assert a == b
    assert a['report_sha256'] == b['report_sha256']
    assert not a['broker_execution_allowed']
