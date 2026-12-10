"""Entire original RFA vectorbt adapter with controlled modeled portfolio test double.

NOT genuine installed vectorbt1.2.1, original full RFA, original broker/venue
receipts or a native engine E2E run. The production adapter source is hash checked.
"""
from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from reflexive.research import vectorbt_engine as module

KINDS = ('close', 'weights', 'value', 'returns', 'assets', 'orders')
DTYPE = np.dtype([
    ('id','i8'), ('col','i8'), ('idx','i8'), ('size','f8'),
    ('price','f8'), ('fees','f8'), ('side','i8'),
])


def inputs():
    idx = pd.date_range('2026-01-05T21:00:00Z', periods=4, freq='B')
    source = pd.DataFrame({'SPY': [100.,101.,102.,103.]},index=idx)
    weights = pd.DataFrame({'SPY':[0.,0.5]},index=idx[:2])
    return source, weights


def portfolio_parts():
    close, _weights = inputs()
    nav = np.array([1000.,1000.,999.949,1000.949],dtype='float64')
    ret = np.r_[nav[0]/1000.-1., nav[1:]/nav[:-1]-1.]
    value = pd.Series(nav,index=close.index)
    returns = pd.Series(ret,index=close.index)
    shares = pd.DataFrame({'SPY':[0.,0.,1.,1.]},index=close.index,dtype='float64')
    rec = np.zeros(1,dtype=DTYPE)
    rec['id']=[0];rec['idx']=[2];rec['col']=[0];rec['size']=[1.]
    rec['price']=[102.];rec['fees']=[.051];rec['side']=[0]
    orders=pd.DataFrame.from_records(rec)
    return value,returns,shares,orders


def run_fake(monkeypatch, close, weights, value, returns, assets, orders):
    class FakePortfolio:
        def value(self): return value
        def returns(self): return returns
        def assets(self): return assets
        @property
        def orders(self): return SimpleNamespace(records=orders)
    class FakeApi:
        @staticmethod
        def from_orders(*a,**kw):
            assert kw['fees']==0.0005
            return FakePortfolio()
    fake=ModuleType('vectorbt'); fake.__path__=[]; fake.Portfolio=FakeApi
    pkg=ModuleType('vectorbt.portfolio');pkg.__path__=[]
    enums=ModuleType('vectorbt.portfolio.enums')
    enums.SizeType=SimpleNamespace(TargetPercent='TargetPercent')
    monkeypatch.setitem(sys.modules,'vectorbt',fake)
    monkeypatch.setitem(sys.modules,'vectorbt.portfolio',pkg)
    monkeypatch.setitem(sys.modules,'vectorbt.portfolio.enums',enums)
    monkeypatch.setattr(module,'version',lambda *_:'1.2.1')
    monkeypatch.setattr(module,'backtest',lambda c,w,*,cost_bps: {
        'returns':pd.Series([0.]*len(c),index=c.index),
        'equity':pd.Series([1.]*len(c),index=c.index)})
    return module.run_vectorbt_backtest(close,weights,cost_bps=5.,starting_cash=1000.)


def test_plain_valid_fake_modeled_cash_and_source_parity(monkeypatch):
    close,weights=inputs()
    result=run_fake(monkeypatch,close,weights,*portfolio_parts())
    assert result['stats']['n_orders']==1
    assert result['broker_execution_allowed'] is False
    assert result['promotion_authorized'] is False
    assert result['modeled_turnover_fraction'].iloc[2]==pytest.approx(.102)


@pytest.mark.parametrize('kind',KINDS)
def test_plain_exact_typed_instance_copy_override_cannot_throw(monkeypatch,kind):
    close,weights=inputs()
    objs=[close,weights,*portfolio_parts()]
    target=objs[KINDS.index(kind)]
    def hostile_copy(*a,**kw):
        raise AssertionError('untrusted caller/native instance copy executed')
    target.copy=hostile_copy
    result=run_fake(monkeypatch,*objs)
    assert result['broker_execution_allowed'] is False
    assert result['stats']['n_orders']==1


@pytest.mark.parametrize('kind',KINDS)
def test_plain_exact_typed_instance_copy_override_cannot_rehabilitate_bad_source(monkeypatch,kind):
    close,weights=inputs()
    objs=[close,weights,*portfolio_parts()]
    original=objs[KINDS.index(kind)]
    bad=pd.DataFrame.copy(original,deep=True) if isinstance(original,pd.DataFrame) else pd.Series.copy(original,deep=True)
    if kind=='close':
        bad.iloc[2,0]=0.0
        expected='close prices must be positive'
    elif kind=='weights':
        bad.iloc[1,0]=1.1
        expected='unlevered long-only'
    elif kind=='value':
        bad.iloc[2]=500.
        expected='returns do not reconcile to NAV'
    elif kind=='returns':
        bad.iloc[2]=0.7
        expected='returns do not reconcile to NAV'
    elif kind=='assets':
        bad.iloc[2,0]=20.
        expected='share holdings do not reconcile'
    elif kind=='orders':
        bad.loc[0,'price']=0.0
        expected='native order economic receipt invalid'
    # Keep genuine invalid typed source but have its copy return a fake-valid one.
    if isinstance(original,pd.DataFrame):
        bad.copy=lambda deep=True:pd.DataFrame.copy(original,deep=deep)
    else:
        bad.copy=lambda deep=True:pd.Series.copy(original,deep=deep)
    objs[KINDS.index(kind)]=bad
    with pytest.raises(ValueError,match=expected):
        run_fake(monkeypatch,*objs)
