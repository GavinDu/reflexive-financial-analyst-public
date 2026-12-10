"""Exercise the actual complete RFA VectorBT adapter path with fake engine only.

Not actual native VectorBT, not actual canonical backtest, and not release evidence.
"""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from reflexive.research import vectorbt_engine as engine

ORDER_DTYPE = np.dtype([
    ('id', 'i8'), ('col', 'i8'), ('idx', 'i8'), ('size', 'f8'),
    ('price', 'f8'), ('fees', 'f8'), ('side', 'i8'),
])


def fake_run(monkeypatch, *, fill_session: int, fill_asset: int = 0,
             include_fill: bool = True):
    index = pd.date_range('2026-01-05', periods=4, freq='B', tz='UTC')
    prices = pd.DataFrame({'SPY': [100.0] * 4,
                           'GLD': [200.0] * 4}, index=index)
    issued = pd.DataFrame({'SPY': [0.1]}, index=index[:1])
    records = np.zeros(int(include_fill), dtype=ORDER_DTYPE)
    if include_fill:
        records['id'] = 0
        records['col'] = fill_asset
        records['idx'] = fill_session
        records['size'] = 1.0 if fill_asset == 0 else 0.5
        records['price'] = 100.0 if fill_asset == 0 else 200.0
        records['fees'] = 0.0
    report = pd.DataFrame.from_records(records)
    positions = pd.DataFrame(0.0, index=index, columns=prices.columns)
    if include_fill:
        positions.iloc[fill_session:, fill_asset] = records['size'][0]
    values = pd.Series([1000.0] * len(index), index=index, dtype='float64')
    returns = pd.Series([0.0] * len(index), index=index, dtype='float64')

    class FakePortfolio:
        def __init__(self):
            self.orders = SimpleNamespace(records=report)
        def value(self): return values
        def returns(self): return returns
        def assets(self): return positions

    def from_orders(*args, **kwargs):
        # Verify real adapter supplies the original one-bar-lag source mask.
        assert kwargs['size'].iloc[1, 0] == 0.1
        assert np.isnan(kwargs['size'].iloc[3, 0])
        assert kwargs['size'].iloc[1, 1] == 0.0
        return FakePortfolio()

    vbt = types.ModuleType('vectorbt')
    vbt.Portfolio = SimpleNamespace(from_orders=from_orders)
    portfolio = types.ModuleType('vectorbt.portfolio')
    enums = types.ModuleType('vectorbt.portfolio.enums')
    enums.SizeType = SimpleNamespace(TargetPercent=6)
    monkeypatch.setitem(sys.modules, 'vectorbt', vbt)
    monkeypatch.setitem(sys.modules, 'vectorbt.portfolio', portfolio)
    monkeypatch.setitem(sys.modules, 'vectorbt.portfolio.enums', enums)
    monkeypatch.setattr(engine, 'version', lambda x: '1.2.1')
    monkeypatch.setattr(engine, 'backtest', lambda close, weights, cost_bps: {
        'returns': returns.copy(), 'equity': pd.Series(1.0, index=index)
    })
    return engine.run_vectorbt_backtest(prices, issued, starting_cash=1000.0,
                                        cost_bps=0.0)


@pytest.mark.parametrize('wrong_session', [0, 2, 3])
def test_real_adapter_denies_forged_but_accounting_consistent_native_session(monkeypatch, wrong_session):
    # Without source-intent guard, every cash/NAV/share replay is consistent,
    # and the actual old adapter incorrectly accepts an unissued native order.
    with pytest.raises(ValueError, match='unscheduled source intent'):
        fake_run(monkeypatch, fill_session=wrong_session)


def test_real_adapter_rejects_buy_for_zero_target_asset(monkeypatch):
    with pytest.raises(ValueError, match='zero target source intent'):
        fake_run(monkeypatch, fill_session=1, fill_asset=1)


def test_real_adapter_accepts_legit_modeled_source_intent_but_no_promotion(monkeypatch):
    result = fake_run(monkeypatch, fill_session=1)
    assert result['stats']['n_orders'] == 1
    assert result['model_only'] is True
    assert result['broker_execution_allowed'] is False
    assert result['promotion_authorized'] is False
    assert result['economic_edge_proven'] is False


def test_real_adapter_accepts_empty_native_order_report(monkeypatch):
    result = fake_run(monkeypatch, fill_session=1, include_fill=False)
    assert result['stats']['n_orders'] == 0
