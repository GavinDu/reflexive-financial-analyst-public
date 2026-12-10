"""Unmocked RFA paper_fills => paper_event_ledger cost/cash agreement.

These are retrospective modeled BAR fills, NEVER broker or venue receipts.
"""
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from reflexive.research.paper_event_ledger import (
    PaperLedgerPolicy,
    PaperOrder,
    PaperTransition,
    order_plan_sha256,
    replay_paper_events,
)
from reflexive.research.paper_fills import FillAssumptions, simulate_limit_fill

T0=datetime(2026,11,19,17,tzinfo=UTC)
def t(sec):return (T0+timedelta(seconds=sec)).isoformat()


def model(order, start, end, quote, volume, already_filled=0.0, halted=False, assumptions=None):
    assert end > start > quote
    data={'symbol': order.symbol, 'side': order.side, 'quantity': order.quantity,
              'limit_price': order.limit_price, 'lot_size': 1.,
              'submitted_at': t(1), 'commission_bps': 2.}
    bar={'symbol': order.symbol, 'start_at': t(start), 'end_at': t(end),
             'quote_asof': t(quote), 'bid': 99.9, 'ask': 100.1,
             'volume': volume, 'volatility': .01, 'halted': halted}
    return simulate_limit_fill(data,bar,assumptions=assumptions or FillAssumptions(),
                               already_filled=already_filled,evaluated_at=t(end+1))


def p(order):
    return PaperLedgerPolicy(decision_asof=t(0),replay_asof=t(120),
          order_plan_sha256=order_plan_sha256([order]),minimum_cash_usd=0.,
          max_modeled_fee_bps=10.,max_quote_age_seconds=120)


def ev(order,seq,kind,occurred,known,fill=None,quote=None):
    kwargs={}
    if fill is not None:
        kwargs.update(fill_quantity=fill['filled_quantity'],fill_price=fill['fill_price'],
                      fee_usd=fill['commission'],quote_at=t(quote))
    return PaperTransition(event_id=f'{order.order_id}:{seq}',order_id=order.order_id,
             sequence=seq,kind=kind,occurred_at=t(occurred),known_at=t(known),**kwargs)


def replay(order,transitions,cash=50000.,shares=None):
    return replay_paper_events(orders=[order],transitions=transitions,
                    initial_cash_usd=cash,initial_shares=shares or {'SPY':0.},policy=p(order))


def assert_research_only(out):
    for key in ('broker_execution_allowed','order_submission_authorized',
                'new_risk_authorized','subfills_attested_by_broker',
                'native_nautilus_subfill_stream_attested','source_clock_independently_attested'):
        assert out[key] is False


def check_financial_parity(order, fills, report, initial_cash=50000., initial_owned=0.):
    net=Decimal(str(initial_cash))
    q=Decimal(str(initial_owned))
    for f in fills:
        notional=Decimal(str(f['filled_quantity']))*Decimal(str(f['fill_price']))
        fee=Decimal(str(f['commission']))
        if order.side=='BUY':
            net-=notional+fee;q+=Decimal(str(f['filled_quantity']))
        else:
            net+=notional-fee;q-=Decimal(str(f['filled_quantity']))
    assert Decimal(str(report['cash_total_usd']))==net
    assert Decimal(str(report['owned_shares']['SPY']))==q
    assert report['modeled_total_fees_usd']==sum(f['commission'] for f in fills)
    assert_research_only(report)


def test_full_buy_one_bar_actual_fill_and_actual_ledger():
    order=PaperOrder(order_id='buy:one',symbol='SPY',side='BUY',quantity=100.,limit_price=105.)
    fill=model(order,start=3,end=10,quote=2,volume=10000)
    assert fill['status']=='paper_simulated_full'
    records=[ev(order,1,'SUBMIT',1,1),ev(order,2,'ACK',2,2),ev(order,3,'FILL',10,11,fill,quote=2)]
    out=replay(order,records)
    check_financial_parity(order,[fill],out)
    assert out['orders'][order.order_id]['status']=='FILLED'
    assert out['cash_reserved_usd']==0


def test_partial_then_full_actual_model_fee_and_ledger_reconcile():
    order=PaperOrder(order_id='buy:partial',symbol='SPY',side='BUY',quantity=300.,limit_price=105.)
    f1=model(order,start=3,end=10,quote=2,volume=10000)
    assert f1['status']=='paper_simulated_partial' and f1['filled_quantity']==200
    f2=model(order,start=14,end=20,quote=13,volume=10000,already_filled=f1['filled_quantity'])
    assert f2['status']=='paper_simulated_full' and f2['filled_quantity']==100
    events=[ev(order,1,'SUBMIT',1,1),ev(order,2,'ACK',2,2),
            ev(order,3,'PARTIAL_FILL',10,11,f1,quote=2),
            ev(order,4,'FILL',20,21,f2,quote=13)]
    out=replay(order,events)
    check_financial_parity(order,[f1,f2],out)
    assert out['orders'][order.order_id]['remaining']==0


def test_partial_then_cancel_releases_model_reserve_without_second_fill():
    order=PaperOrder(order_id='buy:cancel',symbol='SPY',side='BUY',quantity=300.,limit_price=105.)
    f1=model(order,start=3,end=10,quote=2,volume=10000)
    assert f1['filled_quantity']==200
    events=[ev(order,1,'SUBMIT',1,1),ev(order,2,'ACK',2,2),
            ev(order,3,'PARTIAL_FILL',10,11,f1,quote=2),ev(order,4,'CANCEL',18,18)]
    out=replay(order,events)
    check_financial_parity(order,[f1],out)
    assert out['cash_reserved_usd']==0
    assert out['orders'][order.order_id]['status']=='CANCELED'
    assert len(out['fills'])==1


def test_strict_original_ledger_refuses_fee_over_policy():
    order=PaperOrder(order_id='buy:badfee',symbol='SPY',side='BUY',quantity=100.,limit_price=105.)
    fill=model(order,start=3,end=10,quote=2,volume=10000,
               assumptions=FillAssumptions(commission_bps=25.))
    assert fill['status']=='paper_simulated_full'
    events=[ev(order,1,'SUBMIT',1,1),ev(order,2,'ACK',2,2),ev(order,3,'FILL',10,11,fill,quote=2)]
    with pytest.raises(ValueError,match='modeled fee exceeds reserved policy maximum'):
        replay(order,events)


def test_ledger_does_not_infer_fill_from_halted_bar():
    order=PaperOrder(order_id='buy:nofill',symbol='SPY',side='BUY',quantity=100.,limit_price=105.)
    bad=model(order,start=3,end=10,quote=2,volume=10000,halted=True)
    assert bad['filled_quantity']==0 and bad['reason_code']=='market_halted'
    events=[ev(order,1,'SUBMIT',1,1),ev(order,2,'ACK',2,2),ev(order,3,'CANCEL',11,11)]
    out=replay(order,events)
    assert out['fills']==[] and out['owned_shares']['SPY']==0
    assert out['cash_total_usd']==50000
    assert_research_only(out)


def test_full_owned_share_sell_keeps_proceeds_net_of_model_fee():
    order=PaperOrder(order_id='sell:owned',symbol='SPY',side='SELL',quantity=50.,limit_price=90.)
    fill=model(order,start=3,end=10,quote=2,volume=10000)
    assert fill['status']=='paper_simulated_full'
    assert fill['fill_price']<99.9
    events=[ev(order,1,'SUBMIT',1,1),ev(order,2,'ACK',2,2),ev(order,3,'FILL',10,11,fill,quote=2)]
    out=replay(order,events,cash=50000.,shares={'SPY':100.})
    check_financial_parity(order,[fill],out,initial_owned=100.)
    assert out['owned_shares']['SPY']==50.
    assert out['orders'][order.order_id]['status']=='FILLED'
    assert_research_only(out)


def test_unfunded_sell_order_denied_even_when_model_produces_price():
    order=PaperOrder(order_id='sell:short',symbol='SPY',side='SELL',quantity=50.,limit_price=90.)
    fill=model(order,start=3,end=10,quote=2,volume=10000)
    assert fill['status']=='paper_simulated_full'
    events=[ev(order,1,'SUBMIT',1,1),ev(order,2,'ACK',2,2),ev(order,3,'FILL',10,11,fill,quote=2)]
    with pytest.raises(ValueError,match='insufficient free owned shares'):
        replay(order,events,cash=50000.,shares={'SPY':0.})


def test_stale_quote_bar_does_not_generate_a_funded_fill():
    order=PaperOrder(order_id='buy:stale',symbol='SPY',side='BUY',quantity=100.,limit_price=105.)
    stale=model(order,start=3,end=10,quote=-200,volume=10000)
    assert stale['status']=='blocked'
    assert stale['reason_code']=='stale_or_future_quote'
    events=[ev(order,1,'SUBMIT',1,1),ev(order,2,'ACK',2,2),ev(order,3,'CANCEL',11,11)]
    out=replay(order,events)
    assert out['fills']==[]
    assert out['cash_total_usd']==50000.0
    assert out['owned_shares']['SPY']==0.0
    assert_research_only(out)
