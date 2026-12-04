"""Full RFA research-adapter record bridge against the pinned 1.2.1 shape.

The Portfolio object is a controlled test double. This verifies the *actual*
run adapter rejects forged model receipts, NOT genuine vectorbt engine E2E.
"""
from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from reflexive.research import vectorbt_engine as m

_ORDER_DTYPE = np.dtype([
    ('id', 'i8'), ('col', 'i8'), ('idx', 'i8'), ('size', 'f8'),
    ('price', 'f8'), ('fees', 'f8'), ('side', 'i8'),
])


def native(rows=1):
    values = np.zeros(rows, dtype=_ORDER_DTYPE)
    values['id'] = np.arange(rows)
    values['col'] = 0
    values['idx'] = 1
    values['size'] = 1.0
    values['price'] = 101.0
    values['fees'] = 0.0505
    values['side'] = 0
    return pd.DataFrame.from_records(values)


def market():
    ix = pd.date_range('2026-01-05T21:00:00Z', periods=4, freq='B')
    close = pd.DataFrame({'SPY': [100., 101., 102., 103.]}, index=ix)
    target = pd.DataFrame({'SPY': [0., .5]}, index=ix[:2])
    return close, target


def run_fake(monkeypatch, records, *, scenario="one_buy"):
    close, targets = market()
    # Independently hand-calculated cash/share/Nav fixtures. Do not call
    # the production reconciliation code to manufacture test evidence.
    if scenario == "one_buy":
        nav = [1000., 999.9495, 1000.9495, 1001.9495]
        shares = [0., 1., 1., 1.]
    elif scenario == "flat":
        nav = [1000.] * len(close)
        shares = [0.] * len(close)
    elif scenario == "round_trip":
        nav = [1000., 999.899, 999.899, 999.899]
        shares = [0.] * len(close)
    else:
        raise ValueError("unknown source test scenario")
    original_orders = records
    class FakePortfolio:
        orders = SimpleNamespace(records=original_orders)
        def value(self):
            return pd.Series(nav, index=close.index)
        def returns(self):
            curve = np.asarray(nav, dtype=float)
            return pd.Series(np.r_[curve[0] / 1000. - 1.,
                                   curve[1:] / curve[:-1] - 1.], index=close.index)
        def assets(self):
            return pd.DataFrame({'SPY':shares}, index=close.index)
    class FakePortfolioAPI:
        @staticmethod
        def from_orders(*args, **kwargs):
            assert kwargs['fees'] == pytest.approx(5/10000)
            assert kwargs['init_cash'] == 1000.
            assert kwargs['cash_sharing'] is True
            assert kwargs['group_by'] is True
            return FakePortfolio()
    fake = ModuleType('vectorbt')
    fake.__path__ = []
    fake.Portfolio = FakePortfolioAPI
    pkg = ModuleType('vectorbt.portfolio')
    pkg.__path__ = []
    enums = ModuleType('vectorbt.portfolio.enums')
    enums.SizeType = SimpleNamespace(TargetPercent='TargetPercent')
    monkeypatch.setitem(sys.modules, 'vectorbt', fake)
    monkeypatch.setitem(sys.modules, 'vectorbt.portfolio', pkg)
    monkeypatch.setitem(sys.modules, 'vectorbt.portfolio.enums', enums)
    monkeypatch.setattr(m, 'version', lambda _: '1.2.1')
    monkeypatch.setattr(m, 'backtest', lambda *a,**kw:{
        'returns': pd.Series([0.]*len(close),index=close.index),
        'equity': pd.Series([1.]*len(close),index=close.index)}, raising=False)
    return m.run_vectorbt_backtest(close, targets, starting_cash=1000., cost_bps=5.)


def test_native_dtype_fields_current_model():
    # Placeholder for a real pinned-engine check: only the model shape here.
    assert list(_ORDER_DTYPE.names) == ['id','col','idx','size','price','fees','side']


def test_valid_native_receipt_is_attributed_to_actual_source_bar(monkeypatch):
    report = run_fake(monkeypatch, native())
    assert report['stats']['n_orders'] == 1
    assert report['modeled_turnover_fraction'].iloc[1] == pytest.approx(101/1000)
    assert report['modeled_fee_fraction'].iloc[1] == pytest.approx(.0505/1000)
    assert report['broker_execution_allowed'] is False
    assert report['source_truth_attested'] is False
    assert report['promotion_authorized'] is False


def test_empty_native_receipts_keep_zero_fee_and_turnover(monkeypatch):
    report = run_fake(monkeypatch, native(0), scenario="flat")
    assert report['stats']['n_orders'] == 0
    assert report['modeled_turnover_fraction'].eq(0).all()
    assert report['modeled_fee_fraction'].eq(0).all()


@pytest.mark.parametrize('field,new', [
    ('id', [0,0]), ('id', [-1,1]),
    ('col', [0,1]), ('col', [-1,0]),
    ('side', [0,3]), ('side', [-1,0]),
    ('idx', [1,6]), ('idx', [-1,1]),
])
def test_reject_native_identity_side_asset_session_errors(monkeypatch, field, new):
    df = native(2)
    df[field] = np.asarray(new, dtype='int64')
    with pytest.raises(ValueError, match='native order'):
        run_fake(monkeypatch, df)


@pytest.mark.parametrize('field,new', [
    ('idx', [1.9, 1.0]),
    ('idx', ['1', '2']),
    ('idx', [True, False]),
    ('size', ['1.0', '2.0']),
    ('price', ['101.0', '102.0']),
    ('fees', [False, True]),
    ('side', ['0', '1']),
])
def test_no_coercion_of_native_schema_fields(monkeypatch, field, new):
    df=native(2)
    df[field]=new
    with pytest.raises(ValueError,match='native order|native v1'):
        run_fake(monkeypatch,df)


@pytest.mark.parametrize('field', ['id','col','side'])
def test_native_identity_columns_are_required(monkeypatch, field):
    df=native().drop(columns=[field])
    with pytest.raises(ValueError,match='native v1'):
        run_fake(monkeypatch,df)


def test_native_schema_rejects_unexpected_extra_column(monkeypatch):
    df=native()
    df['is_verified']=True
    with pytest.raises(ValueError,match='native v1'):
        run_fake(monkeypatch,df)


@pytest.mark.parametrize('field,value', [('size',-1.),('price',0.),('fees',-0.1),('price',float('nan')),('size',1e-320)])
def test_native_economics_must_be_finite_positive_and_nonzero_notional(monkeypatch,field,value):
    df=native()
    df.loc[0,field]=value
    if field=='size' and value==1e-320:
        df.loc[0,'price']=1e-320  # subnormal product rounds to zero
    with pytest.raises(ValueError,match='native order'):
        run_fake(monkeypatch,df)


class ForgedDataFrame(pd.DataFrame):
    @property
    def _constructor(self):
        return ForgedDataFrame
    def __len__(self):
        raise AssertionError('forged native receipt must be rejected before len')


def test_native_receipt_subclass_cannot_override_len_or_field_reads(monkeypatch):
    with pytest.raises(ValueError,match='native v1'):
        run_fake(monkeypatch, ForgedDataFrame(native()))


def test_valid_buy_and_sell_are_model_only(monkeypatch):
    df=native(2)
    df['side']=np.array([0,1],dtype='int64')
    report=run_fake(monkeypatch,df, scenario="round_trip")
    assert report['stats']['n_orders']==2
    assert report['economic_edge_proven'] is False
