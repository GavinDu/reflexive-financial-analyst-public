"""Protect the actual Nautilus v1 report row identity from forged index metadata.

Research only. Neither source simulator fees nor original broker ACK/fills are attested.
"""
import pandas as pd
import pytest

from reflexive.research.native_execution_events import (
    model_native_eod_cash_ledger,
    reconcile_native_execution_events,
)

DATES = pd.date_range('2026-11-16T21:00:00Z', periods=3, freq='D')

class ForgedUnique(pd.CategoricalIndex):
    @property
    def is_unique(self):
        return True

class ExplodingUnique(pd.CategoricalIndex):
    @property
    def is_unique(self):
        raise AssertionError('untrusted native index uniqueness getter executed')


def reports():
    final = pd.DataFrame([{'instrument_id':'SPY.SIM', 'side':'BUY',
        'status':'FILLED','filled_qty':'1','avg_px':'101','ts_last':DATES[1]}],
        index=pd.Index(['ORDER0'],name='client_order_id'))
    events = pd.DataFrame([{'last_qty':'1','last_px':'101',
        'ts_event':DATES[1],'ts_init':DATES[1], 'trade_id':'TRADE0',
        'event_id':'EVENT0','instrument_id':'SPY.SIM','order_side':'BUY',
        'currency':'USD','commission':'0.05 USD'}],
        index=pd.Index(['ORDER0'],name='client_order_id'))
    close = pd.DataFrame({'SPY':[100.,101.,102.]},index=DATES)
    return final,events,close


def entry(mode,final,events,close):
    if mode=='reconcile':
        return reconcile_native_execution_events(final,events)
    return model_native_eod_cash_ledger(final,events,close,starting_cash=1000.)


@pytest.mark.parametrize('mode',['reconcile','cash'])
def test_duplicate_final_orders_with_forged_is_unique_rejected(mode):
    final,events,close=reports()
    final=pd.concat([final,final],axis=0)
    final.index=ForgedUnique(['ORDER0','ORDER0'],name='client_order_id')
    assert final.index.is_unique
    assert not pd.CategoricalIndex(final.index).is_unique
    with pytest.raises(ValueError,match='incomplete|plain.*index'):
        entry(mode,final,events,close)


@pytest.mark.parametrize('mode',['reconcile','cash'])
def test_single_valid_row_but_nonplain_final_index_rejected(mode):
    final,events,close=reports()
    final.index=ForgedUnique(['ORDER0'],name='client_order_id')
    with pytest.raises(ValueError,match='incomplete|plain.*index'):
        entry(mode,final,events,close)


@pytest.mark.parametrize('mode',['reconcile','cash'])
def test_native_event_index_subclass_rejected_even_if_one_fill(mode):
    final,events,close=reports()
    events.index=ForgedUnique(['ORDER0'],name='client_order_id')
    with pytest.raises(ValueError,match='incomplete|plain.*index'):
        entry(mode,final,events,close)


def test_hostile_final_order_index_getter_not_executed():
    final,events,_=reports()
    final.index=ExplodingUnique(['ORDER0'],name='client_order_id')
    with pytest.raises(ValueError,match='incomplete|plain.*index'):
        reconcile_native_execution_events(final,events)


def test_normal_named_string_index_and_model_cash_unchanged():
    final,events,close=reports()
    assert type(final.index) is pd.Index
    assert type(events.index) is pd.Index
    result=reconcile_native_execution_events(final,events)
    assert result['status']=='MODEL_ONLY_EXECUTIONS_RECONCILED'
    assert result['n_orders']==result['n_executions']==1
    ledger=model_native_eod_cash_ledger(final,events,close,starting_cash=1000.)
    assert ledger['status']=='MODEL_ONLY_EOD_CASH_LEDGER'
    assert ledger['research_usd_commissions_debited']=='0.05'
    assert ledger['broker_execution_allowed'] is False


def test_two_partial_fills_duplicate_plain_event_client_id_are_allowed():
    final,events,_=reports()
    final.loc['ORDER0','filled_qty']='2'
    events=pd.concat([events,events],axis=0)
    events.iloc[1,events.columns.get_loc('trade_id')]='TRADE1'
    events.iloc[1,events.columns.get_loc('event_id')]='EVENT1'
    assert type(events.index) is pd.Index
    assert not events.index.is_unique
    result=reconcile_native_execution_events(final,events)
    assert result['n_orders']==1
    assert result['n_executions']==2
    assert result['n_multi_execution_orders']==1


def test_actual_duplicate_plain_final_index_still_rejected():
    final,events,_=reports()
    final=pd.concat([final,final],axis=0)
    with pytest.raises(ValueError,match='incomplete'):
        reconcile_native_execution_events(final,events)


def test_zero_row_default_range_indexes_still_mean_zero_model_orders():
    result=reconcile_native_execution_events(pd.DataFrame(),pd.DataFrame())
    assert result['status']=='MODEL_ONLY_ZERO_EVENTS'
    assert result['broker_execution_allowed'] is False
