"""RFA native execution receipt cardinality is based on ROWS, not pandas.empty.

These cases exercise the entire byte-identical RFA production reconciler; only
its containing module was reconstructed from GitHub source for local testing.
"""
from decimal import getcontext

import pandas as pd
import pytest

from reflexive.research.native_execution_events import (
    reconcile_native_execution_events as reconcile,
)


def row_only(n):
    return pd.DataFrame(index=pd.Index([f'ORDER{i}' for i in range(n)], name='client_order_id'))


def zero_rows(*, schema=False):
    if schema:
        return pd.DataFrame(columns=['instrument_id','side'], index=pd.Index([],name='client_order_id'))
    return pd.DataFrame()


@pytest.mark.parametrize('order_count,event_count',[
    (1,0),(0,1),(1,1),(2,1),(1,2),(2,2),(10,10),
])
def test_nonzero_rows_must_never_be_labeled_zero_executions(order_count, event_count):
    final=row_only(order_count)
    events=row_only(event_count)
    assert final.empty and events.empty  # show dangerous Pandas semantics
    assert len(final)+len(events)>0
    with pytest.raises(ValueError, match='incomplete'):
        reconcile(final,events)


@pytest.mark.parametrize('order_count,event_count',[(1,0),(0,1),(1,1),(2,0),(0,2)])
def test_typed_zero_row_counterpart_does_not_hide_present_rows(order_count,event_count):
    final=row_only(order_count) if order_count else zero_rows(schema=True)
    events=row_only(event_count) if event_count else zero_rows(schema=True)
    with pytest.raises(ValueError, match='incomplete'):
        reconcile(final,events)


@pytest.mark.parametrize('schema',[False,True])
def test_genuinely_zero_row_receipts_are_allowed_and_cannot_authorize_trading(schema):
    result=reconcile(zero_rows(schema=schema),zero_rows(schema=schema))
    assert result['status']=='MODEL_ONLY_ZERO_EVENTS'
    assert result['n_orders']==result['n_executions']==0
    assert result['broker_execution_allowed'] is False
    assert result['original_broker_receipts_attested'] is False


def valid_pair(*, multiple=False):
    t=pd.Timestamp('2026-11-21T21:00Z')
    t0=pd.Timestamp('2026-11-21T20:59Z')
    final=pd.DataFrame([{
        'instrument_id':'SPY.SIM','side':'BUY','status':'FILLED',
        'filled_qty':'2','avg_px':'100','ts_last':t,
    }],index=pd.Index(['ORDER0'],name='client_order_id'))
    if multiple:
        rows=[{'last_qty':'1','last_px':'99','ts_event':t0,'ts_init':t0,'trade_id':'TRADE0','event_id':'EVENT0','instrument_id':'SPY.SIM','order_side':'BUY','currency':'USD','commission':'0.25 USD'},
              {'last_qty':'1','last_px':'101','ts_event':t,'ts_init':t,'trade_id':'TRADE1','event_id':'EVENT1','instrument_id':'SPY.SIM','order_side':'BUY','currency':'USD','commission':'0.25 USD'}]
    else:
        rows=[{'last_qty':'2','last_px':'100','ts_event':t,'ts_init':t,'trade_id':'TRADE0','event_id':'EVENT0','instrument_id':'SPY.SIM','order_side':'BUY','currency':'USD','commission':'0.50 USD'}]
    events=pd.DataFrame(rows,index=pd.Index(['ORDER0']*len(rows),name='client_order_id'))
    return final, events


@pytest.mark.parametrize('multiple',[False,True])
def test_genuine_native_full_receipts_still_reconcile(multiple):
    final, events=valid_pair(multiple=multiple)
    result=reconcile(final,events)
    assert result['status']=='MODEL_ONLY_EXECUTIONS_RECONCILED'
    assert result['n_orders']==1
    assert result['n_executions']==(2 if multiple else 1)
    assert result['n_multi_execution_orders']==(1 if multiple else 0)
    assert result['modeled_usd_commissions_in_individual_receipts']=='0.50'
    assert result['broker_execution_allowed'] is False


def test_valid_inputs_unchanged_by_reconciler():
    final,events=valid_pair()
    before_f=final.copy(deep=True);before_e=events.copy(deep=True)
    reconcile(final,events)
    pd.testing.assert_frame_equal(final,before_f)
    pd.testing.assert_frame_equal(events,before_e)


def test_reported_fee_precision_is_independent_of_caller_decimal_context():
    old=getcontext().prec
    try:
        getcontext().prec=3
        final,events=valid_pair(multiple=True)
        result=reconcile(final,events)
        assert result['modeled_usd_commissions_in_individual_receipts']=='0.50'
    finally:
        getcontext().prec=old


def test_missing_individual_receipt_not_misrepresented_as_empty_run():
    final,_=valid_pair()
    with pytest.raises(ValueError, match='incomplete'):
        reconcile(final,zero_rows())


def test_missing_final_receipt_not_misrepresented_as_empty_run():
    _,events=valid_pair()
    with pytest.raises(ValueError, match='incomplete'):
        reconcile(zero_rows(),events)
