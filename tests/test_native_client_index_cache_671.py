"""#671: cache-independent native modeled client-order ID admission.

Tests exercise a reconstructed original GitHub prefix + full reconciler,
with a narrow label-validation change. Native engines are not installed.
"""
import pandas as pd
import pytest

from reflexive.research.native_execution_events import (
    reconcile_native_execution_events as reconcile,
)

T = pd.Timestamp('2026-11-21T21:00:00Z')


def reports():
    order = pd.DataFrame([{'status':'FILLED', 'filled_qty':'1',
       'avg_px':'101','ts_last':T,'instrument_id':'SPY.SIM','side':'BUY'}],
       index=pd.Index(['ORDER0'],name='client_order_id'))
    event = pd.DataFrame([{'last_qty':'1','last_px':'101',
       'ts_event':T,'ts_init':T, 'commission':'0.05 USD','currency':'USD',
       'trade_id':'TRADE0','event_id':'EVENT0',
       'instrument_id':'SPY.SIM','order_side':'BUY'}],
       index=pd.Index(['ORDER0'],name='client_order_id'))
    return order,event


def falsify_duplicate_index_cache(index):
    assert type(index) is pd.Index
    assert len(index)==2 and list(index)==['ORDER0','ORDER0']
    assert not index.is_unique
    # Exact ordinary pandas indexes allow untrusted/caller-mutated cache state.
    index._cache['is_unique']=True
    assert index.is_unique
    assert pd.DataFrame.copy(pd.DataFrame(index=index),deep=True).index.is_unique


def duplicate_report():
    final,events=reports()
    final=pd.concat([final,final])
    falsify_duplicate_index_cache(final.index)
    return final,events


def test_duplicate_final_client_ids_with_forged_built_in_index_cache_rejected():
    final,events=duplicate_report()
    with pytest.raises(ValueError,match='incomplete|duplicate|identity'):
        reconcile(final,events)


def test_duplicate_final_ids_without_cache_forgery_rejected():
    final,events=reports()
    with pytest.raises(ValueError,match='incomplete|duplicate'):
        reconcile(pd.concat([final,final]),events)


def test_legitimate_one_order_one_fill():
    final,events=reports()
    out=reconcile(final,events)
    assert out['n_orders']==out['n_executions']==1
    assert out['broker_execution_allowed'] is False


def test_two_independent_orders_and_fills_remain_separate():
    final,events=reports()
    final2=pd.DataFrame.copy(final,deep=True)
    final2.index=pd.Index(['ORDER1'],name='client_order_id')
    event2=pd.DataFrame.copy(events,deep=True)
    event2.index=pd.Index(['ORDER1'],name='client_order_id')
    event2.loc['ORDER1','event_id']='EVENT1'
    event2.loc['ORDER1','trade_id']='TRADE1'
    x=reconcile(pd.concat([final,final2]),pd.concat([events,event2]))
    assert x['n_orders']==2 and x['n_executions']==2
    assert x['broker_execution_allowed'] is False


def test_valid_partial_fills_repeated_event_index_allowed():
    final,events=reports()
    final.loc['ORDER0','filled_qty']='2'
    e2=pd.DataFrame.copy(events,deep=True)
    e2.loc['ORDER0','trade_id']='TRADE1'
    e2.loc['ORDER0','event_id']='EVENT1'
    x=reconcile(final,pd.concat([events,e2]))
    assert x['n_orders']==1 and x['n_executions']==2
    assert x['n_multi_execution_orders']==1
    assert x['modeled_usd_commissions_in_individual_receipts']=='0.10'


def test_zero_events_retain_model_only():
    out=reconcile(pd.DataFrame(),pd.DataFrame())
    assert out['status']=='MODEL_ONLY_ZERO_EVENTS'
    assert out['broker_execution_allowed'] is False


def test_original_final_id_missing_rejected_even_with_false_hasnans_cache():
    final,events=reports()
    final.index=pd.Index([None],name='client_order_id')
    # This cached metadata cannot be trusted for admission.
    final.index._cache['hasnans']=False
    with pytest.raises(ValueError,match='incomplete|identity'):
        reconcile(final,events)


def test_exact_index_wrong_name_is_rejected():
    final,events=reports()
    final.index=pd.Index(['ORDER0'],name='forged')
    with pytest.raises(ValueError,match='indexes'):
        reconcile(final,events)


def test_source_frame_subclass_still_rejected():
    final,events=reports()
    class Forged(pd.DataFrame):
        def __len__(self): raise AssertionError('bad length invoked')
    with pytest.raises(TypeError,match='DataFrames'):
        reconcile(Forged(final),events)
