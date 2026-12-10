"""Regression controls on the unmocked original four-module bar→fill→ledger flow."""
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from reflexive.research.paper_bar_source_windows import ModeledBarReceipt
from reflexive.research.paper_event_ledger import (
    PaperLedgerPolicy,
    PaperOrder,
    order_plan_sha256,
)
from reflexive.research.paper_fills import FillAssumptions
from reflexive.research.paper_multi_bar_event_bridge import (
    replay_multi_modeled_bar_fills,
)


def bar(i=0, *, halted=False, volume=10000.0):
    s=datetime(2026,11,19,12+i*2,tzinfo=UTC)
    return ModeledBarReceipt(symbol='SPY',source_id=f'spy:control:{i}',
        start_at=s.isoformat(),end_at=(s+timedelta(seconds=45)).isoformat(),
        first_available_at=(s+timedelta(seconds=46)).isoformat(),
        quote_at=(s-timedelta(seconds=20)).isoformat(),
        quote_first_available_at=(s-timedelta(seconds=10)).isoformat(),
        halted=halted,bid=99.9,ask=100.1,volume=volume,volatility=.01)


def call(*,side='BUY',quantity=300.0,bars=None,shares=None,cash=50000.0,
         request=None,cancel=None,assumptions=None,lot=1.0):
    order=PaperOrder(order_id=f'quant:control:{side}',symbol='SPY',
       side=side,quantity=quantity,limit_price=101.0 if side=='BUY' else 98.0)
    pol=PaperLedgerPolicy(decision_asof='2026-11-19T10:00:00Z',
       replay_asof='2026-11-19T19:00:00Z',order_plan_sha256=order_plan_sha256([order]),
       minimum_cash_usd=100.0,max_modeled_fee_bps=100.0,
       max_quote_age_seconds=120,sell_proceeds_reuse_delay_seconds=3600)
    return replay_multi_modeled_bar_fills(order=order,bars=[bar(0),bar(1)] if bars is None else bars,
        submitted_at='2026-11-19T11:00:00Z',assumptions=assumptions or FillAssumptions(),
        policy=pol,initial_cash_usd=cash,initial_shares={} if shares is None else shares,
        cancellation_requested_at=request,cancellation_at=cancel,lot_size=lot)


def test_two_bar_buy_is_conserved():
    r=call()
    l=r['funded_paper_replay']
    assert l['orders']['quant:control:BUY']['status']=='FILLED'
    assert [f['quantity'] for f in l['fills']]==[200,100]
    assert l['owned_shares']['SPY']==300
    assert l['cash_reserved_usd']==0
    assert l['cash_total_usd']==pytest.approx(50000-sum(
        f['quantity']*f['price']+f['modeled_fee_usd'] for f in l['fills']))
    assert r['report_sha256']==call()['report_sha256']
    assert r['source_vendor_attested'] is False
    assert r['broker_execution_allowed'] is False


def test_partial_then_halted_keeps_reserved_unfilled_cash():
    r=call(bars=[bar(0),bar(1,halted=True)])
    l=r['funded_paper_replay']
    assert l['orders']['quant:control:BUY']['status']=='PARTIALLY_FILLED'
    assert l['owned_shares']['SPY']==200
    assert l['cash_reserved_usd']==pytest.approx(100*101*1.01)
    assert len(l['fills'])==1


def test_cancellation_after_first_bar_does_not_erase_partial_fill():
    r=call(request='2026-11-19T12:00:30Z',cancel='2026-11-19T13:00:00Z')
    assert r['funded_paper_replay']['orders']['quant:control:BUY']['status']=='CANCELED'
    assert r['funded_paper_replay']['owned_shares']['SPY']==200
    assert r['funded_paper_replay']['cash_reserved_usd']==0
    assert [t['kind'] for t in r['modeled_transitions']]==[
        'SUBMIT','ACK','PARTIAL_FILL','CANCEL']


def test_cancellation_before_first_bar_mints_no_fill():
    r=call(request='2026-11-19T12:00:20Z',cancel='2026-11-19T12:00:30Z')
    assert r['funded_paper_replay']['fills']==[]
    assert r['funded_paper_replay']['cash_total_usd']==50000


def test_cannot_cancel_already_full_order():
    with pytest.raises(ValueError,match='cancel.*full fill'):
        call(request='2026-11-19T14:30:00Z',cancel='2026-11-19T15:00:00Z')


def test_unmarketable_limit_does_not_mint_fill():
    r=call(bars=[replace(bar(0),ask=103),replace(bar(1),ask=103)])
    assert r['funded_paper_replay']['fills']==[]
    assert r['funded_paper_replay']['orders']['quant:control:BUY']['status']=='ACKNOWLEDGED'


def test_sell_owned_shares_without_short():
    r=call(side='SELL',shares={'SPY':300})
    assert r['funded_paper_replay']['owned_shares']['SPY']==0
    assert r['funded_paper_replay']['orders']['quant:control:SELL']['status']=='FILLED'


def test_sell_without_owned_shares_is_rejected():
    with pytest.raises(ValueError,match='insufficient free owned shares'):
        call(side='SELL',shares={'SPY':100})


def test_duplicate_source_ids_are_rejected():
    with pytest.raises(ValueError,match='duplicate source bar'):
        call(bars=[bar(0),replace(bar(1),source_id=bar(0).source_id)])


def test_unfunded_buy_rejected():
    with pytest.raises(ValueError,match='insufficient uncommitted cash'):
        call(cash=10000)


def test_commission_above_ledger_policy_rejected():
    with pytest.raises(ValueError,match='commission exceeds'):
        call(assumptions=FillAssumptions(commission_bps=120.0))


def test_quote_policy_mismatch_rejected():
    with pytest.raises(ValueError,match='quote-age policy differ'):
        call(assumptions=FillAssumptions(max_quote_age_seconds=121))


def test_late_previous_bar_receipt_rejected():
    with pytest.raises(ValueError,match='previous paper receipt not known'):
        call(bars=[replace(bar(0),first_available_at='2026-11-19T14:00:01Z'),bar(1)])


def test_lot_policies_bind_to_distinct_audit_hashes():
    a=call(lot=1.0)
    b=call(lot=2.0)
    assert a['funded_paper_replay']['fills']==b['funded_paper_replay']['fills']
    assert a['report_sha256']!=b['report_sha256']


def test_halted_only_never_executes_orders():
    r=call(bars=[bar(0,halted=True),bar(1,halted=True)])
    assert r['funded_paper_replay']['fills']==[]
    assert r['paper_orders_executed'] is False
    assert r['promotion_authorized'] is False
