"""Real MVP consumer source tested with isolated deterministic stage fixtures."""
import sys
import types

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden import events as event_source
from reflexive.research.hidden.mvp import run_mvp


def _module(name, **functions):
    obj = types.ModuleType(name)
    obj.__dict__.update(functions)
    return obj


def _drive(monkeypatch, state_values, event_rows):
    idx=pd.bdate_range('2026-02-01',periods=12)
    close=pd.DataFrame({'GLD':np.linspace(100,112,12),
                        'VOO':np.linspace(200,212,12)},index=idx)
    factor=pd.DataFrame({'LF1':list(state_values)},index=idx)
    name='reflexive.research.hidden'
    monkeypatch.setitem(sys.modules,name+'.factors',_module(
        name+'.factors',
        extract_latent_factors=lambda r,n:(factor,pd.DataFrame(),pd.Series({'LF1':1.})),
        estimate_betas=lambda *a,**k:{},
        factor_neutral_returns=lambda rets,*a,**k:rets,
        economic_factor_returns=lambda *a,**k:pd.DataFrame()))
    monkeypatch.setitem(sys.modules,name+'.groups',_module(
        name+'.groups',
        group_by_signature=lambda m:{a:0 for a in m.columns} if not m.empty else {},
        group_coherence=lambda *a:0.))
    monkeypatch.setitem(sys.modules,name+'.conflicts',_module(
        name+'.conflicts',
        asset_factor_betas=lambda *a:pd.DataFrame(),
        current_pressures=lambda *a:pd.Series(dtype=float),
        detect_conflicts=lambda *a:pd.DataFrame()))
    monkeypatch.setitem(sys.modules,name+'.distributions',_module(
        name+'.distributions',
        conditional_distributions=lambda *a:pd.DataFrame(),
        scenario_mixture=lambda *a:{'scenarios':[]}))
    monkeypatch.setitem(sys.modules,'data_loader',_module(
        'data_loader',NewsDB=object,default_db_path=lambda:None))
    monkeypatch.setattr(event_source,'detect_price_shocks',
        lambda *a,**k:[{'date':idx[n], 'label':'synthetic',
                        'confidence':.75} for n in event_rows])
    return run_mvp(close=close,assets=['GLD','VOO'],focus=('GLD','VOO'),
                   news_events=[],n_factors=1,horizon=5)


def test_only_one_response_mature_event_is_explicitly_inconclusive(monkeypatch):
    r=_drive(monkeypatch,range(12),[1])
    assert r['n_events']==1
    assert r['n_uncomparable_state_events_excluded']==1
    assert r['synthetic'] is None
    assert r['similar_events'].empty
    assert r['scenarios']=={}
    assert r['broker_execution_allowed'] is False


def test_two_zero_variance_latent_state_events_are_inconclusive(monkeypatch):
    vals=[0.]*6 + list(range(6,12))
    r=_drive(monkeypatch,vals,[1,2])
    assert r['n_events']==2
    assert r['n_uncomparable_state_events_excluded']==2
    assert r['synthetic'] is None and r['scenarios']=={}
    assert r['contradictory']=={}


def test_partial_unknown_event_state_cannot_enter_analog_weights(monkeypatch):
    vals=[0.,1.,np.nan,3.,4.,5.,6.,7.,8.,9.,10.,11.]
    r=_drive(monkeypatch,vals,[0,1,2])
    assert r['n_events']==3
    assert r['n_uncomparable_state_events_excluded']==1
    assert r['synthetic'] is not None
    assert len(r['synthetic']['weights'])==2
    assert r['scenarios'] and r['broker_execution_allowed'] is False


def test_three_measured_state_events_remain_eligible(monkeypatch):
    r=_drive(monkeypatch,list(range(12)),[0,1,2])
    assert r['n_events']==3
    assert r['n_uncomparable_state_events_excluded']==0
    assert r['synthetic'] is not None
    assert set(r['synthetic']['weights']) != set() # has positive numeric weights


def test_current_state_unknown_refuses_entire_mvp(monkeypatch):
    v=list(range(11))+[np.nan]
    with pytest.raises(ValueError,match='current state is not fully observed'):
        _drive(monkeypatch,v,[0,1,2])
