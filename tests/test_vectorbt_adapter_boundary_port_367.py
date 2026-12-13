"""#367 source-exact adapter path, mocked native package only for boundary proof.

These tests confirm the real RFA adapter consumes the checked order records;
never classify this fake portfolio as genuine installed vectorbt v1.2.1 fills.
"""
import sys
from copy import deepcopy
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from reflexive.research import vectorbt_engine as engine


def panel():
    idx = pd.bdate_range('2026-11-09', periods=4, tz='UTC')
    prices = pd.DataFrame({'SPY': [100., 101., 102., 103.],
                           'GLD': [200., 201., 202., 203.]}, index=idx)
    weights = pd.DataFrame({'SPY': [0.2], 'GLD': [0.3]}, index=idx[:1])
    return prices, weights


def native_report():
    values=np.zeros(2,dtype=[('id','i8'),('col','i8'),('idx','i8'),
                             ('size','f8'),('price','f8'),('fees','f8'),('side','i8')])
    values['id']=[0,1];values['col']=[0,1];values['idx']=[1,1]
    values['size']=[2.,1.];values['price']=[101.,201.]
    # Fees follow the adapter's exact native fee rate (cost_bps=5): #549.
    values['fees']=values['size']*values['price']*5./10_000.;values['side']=[0,0]
    return pd.DataFrame.from_records(values)


def moved_receipt(records, *, row, session):
    """Move one receipt to another session at that session's source close.

    The fee and price stay consistent with the source close (#549/#553), so
    the only defect left is the unscheduled session itself.
    """
    prices, __ = panel()
    out = records.copy(deep=True)
    col = int(out.at[row, 'col'])
    price = float(prices.iloc[session, col])
    out.at[row, 'idx'] = session
    out.at[row, 'price'] = price
    out.at[row, 'fees'] = float(out.at[row, 'size']) * price * 5. / 10_000.
    return out


def run_adapter_with_simulated_native(monkeypatch, records):
    """Only the package dependency is a fake; actual RFA adapter is executed."""
    close, weights = panel()
    class FakePortfolio:
        def __init__(self):
            self.orders = SimpleNamespace(records=records)
        def value(self):
            return pd.Series([1_000_000.]*len(close),index=close.index)
        def returns(self):
            return pd.Series([0.]*len(close),index=close.index)
        def assets(self):
            return pd.DataFrame(0.,index=close.index,columns=close.columns)
    observed=[]
    class FakeOrders:
        @staticmethod
        def from_orders(*args,**kwargs):
            observed.append(kwargs)
            return FakePortfolio()
    fake = ModuleType('vectorbt')
    fake.Portfolio = FakeOrders
    enums = ModuleType('vectorbt.portfolio.enums')
    enums.SizeType = SimpleNamespace(TargetPercent='target-percent')
    monkeypatch.setitem(sys.modules,'vectorbt',fake)
    monkeypatch.setitem(sys.modules,'vectorbt.portfolio',ModuleType('vectorbt.portfolio'))
    monkeypatch.setitem(sys.modules,'vectorbt.portfolio.enums',enums)
    monkeypatch.setattr(engine,'version',lambda name:'1.2.1')
    before_close,before_weights=deepcopy(close),deepcopy(weights)
    try:
        return engine.run_vectorbt_backtest(close,weights,cost_bps=5.)
    finally:
        pd.testing.assert_frame_equal(close,before_close)
        pd.testing.assert_frame_equal(weights,before_weights)


def test_real_adapter_uses_checked_order_rows_and_correct_fee_session(monkeypatch):
    out=run_adapter_with_simulated_native(monkeypatch,native_report())
    assert out['stats']['n_orders']==2
    assert out['modeled_fee_fraction'].iloc[0]==0
    assert out['modeled_fee_fraction'].iloc[1]==pytest.approx(.2015/1e6)
    assert out['modeled_turnover_fraction'].iloc[1]==pytest.approx(403/1e6)
    assert not out['broker_execution_allowed']
    assert not out['promotion_authorized']
    assert not out['source_truth_attested']
    assert not out['modeled_session_ledger_attested']


@pytest.mark.parametrize('field,invalid,error',[
    ('idx',1.9,'idx must be int64'),
    ('idx','1','idx must be int64'),
    ('side',True,'side must be int64'),
    ('price','100','price must be float64'),
    ('fees',True,'fees must be float64'),
    ('size',float('nan'),'economic receipt'),
    ('fees',-1.0,'economic receipt'),
    ('col',2,'identity, asset, session or side'),
    ('idx',4,'identity, asset, session or side'),
])
def test_actual_adapter_denies_bad_native_receipt_before_attribution(
    monkeypatch,field,invalid,error,
):
    report=native_report()
    if isinstance(invalid,(str,bool)) or (field in ('idx','side') and type(invalid) is float):
        report[field]=report[field].astype(object)
    report.at[0,field]=invalid
    with pytest.raises(ValueError,match=error):
        run_adapter_with_simulated_native(monkeypatch,report)


def test_actual_adapter_refuses_duplicate_execution_identifier(monkeypatch):
    report=native_report()
    report.at[1,'id']=0
    with pytest.raises(ValueError,match='identity, asset, session or side'):
        run_adapter_with_simulated_native(monkeypatch,report)


def test_actual_adapter_refuses_forged_empty_report_without_exact_schema(monkeypatch):
    with pytest.raises(ValueError,match='schema invalid'):
        run_adapter_with_simulated_native(monkeypatch,pd.DataFrame())
    with pytest.raises(ValueError,match='schema invalid'):
        run_adapter_with_simulated_native(monkeypatch,native_report().iloc[0:0].drop(columns=['side']))


def test_actual_adapter_accepts_empty_typed_report_without_forging_orders(monkeypatch):
    out=run_adapter_with_simulated_native(monkeypatch,native_report().iloc[0:0])
    assert out['stats']['n_orders']==0
    assert (out['modeled_fee_fraction']==0).all()
    assert (out['modeled_turnover_fraction']==0).all()
    assert out['broker_execution_allowed'] is False


def test_wrong_native_library_version_stops_before_loading_execution(monkeypatch):
    close, weights=panel()
    monkeypatch.setattr(engine,'version',lambda _: '1.2.0')
    with pytest.raises(RuntimeError, match='only vectorbt==1.2.1'):
        engine.run_vectorbt_backtest(close,weights)


def test_actual_adapter_does_not_coerce_same_date_intraday_eod(monkeypatch):
    close, weights=panel()
    bad=close.copy()
    marks=list(close.index)
    marks[1]=marks[0]+pd.Timedelta(hours=1)
    bad.index=pd.DatetimeIndex(marks)
    with pytest.raises(ValueError,match='one observed bar per UTC session'):
        engine.run_vectorbt_backtest(bad,weights)
