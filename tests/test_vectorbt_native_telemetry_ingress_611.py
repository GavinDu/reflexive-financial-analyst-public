"""Raw modeled native Portfolio outputs must not be coerced into trustworthy floats.

Uses the complete source-exact run adapter and a deliberately mock Portfolio.
These are NOT native installed vectorbt 1.2.1 execution tests.
"""
from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from reflexive.research import vectorbt_engine as m
from test_vectorbt_native_record_bridge_591 import native


class ForgedSeries(pd.Series):
    @property
    def _constructor(self):
        return ForgedSeries

    def astype(self, *args, **kwargs):
        return pd.Series([1000.0] * len(self), index=self.index, dtype='float64')


class ForgedDataFrame(pd.DataFrame):
    @property
    def _constructor(self):
        return ForgedDataFrame

    def astype(self, *args, **kwargs):
        return pd.DataFrame({'SPY': [0.0] * len(self)}, index=self.index, dtype='float64')


def run(monkeypatch, field=None, transform=None, *, cash=1000.0):
    idx = pd.date_range('2026-01-05T21:00:00Z', periods=4, freq='B')
    close = pd.DataFrame({'SPY': [100.0, 101.0, 102.0, 103.0]}, index=idx)
    target = pd.DataFrame({'SPY': [0.0, 0.5]}, index=idx[:2])
    normal = {
        'nav': pd.Series([cash] * 4, index=idx, dtype='float64'),
        'returns': pd.Series([0.0] * 4, index=idx, dtype='float64'),
        'assets': pd.DataFrame({'SPY': [0.0] * 4}, index=idx, dtype='float64'),
    }
    if field is not None:
        normal[field] = transform(normal[field])

    class Portfolio:
        orders = SimpleNamespace(records=native(0))

        def value(self):
            return normal['nav']

        def returns(self):
            return normal['returns']

        def assets(self):
            return normal['assets']

    class PortfolioAPI:
        @staticmethod
        def from_orders(*args, **kwargs):
            assert kwargs['init_cash'] == cash
            return Portfolio()

    vbt = ModuleType('vectorbt')
    vbt.__path__ = []
    vbt.Portfolio = PortfolioAPI
    pkg = ModuleType('vectorbt.portfolio')
    pkg.__path__ = []
    enums = ModuleType('vectorbt.portfolio.enums')
    enums.SizeType = SimpleNamespace(TargetPercent='TargetPercent')
    monkeypatch.setitem(sys.modules, 'vectorbt', vbt)
    monkeypatch.setitem(sys.modules, 'vectorbt.portfolio', pkg)
    monkeypatch.setitem(sys.modules, 'vectorbt.portfolio.enums', enums)
    monkeypatch.setattr(m, 'version', lambda _: '1.2.1')
    monkeypatch.setattr(m, 'backtest', lambda *a, **kw: {
        'returns': pd.Series([0.0] * 4, index=idx),
        'equity': pd.Series([1.0] * 4, index=idx),
    }, raising=False)
    return m.run_vectorbt_backtest(close, target, starting_cash=cash, cost_bps=5.0)


def as_strings(x):
    return x.astype(str)


def as_bool(x):
    return x.astype(bool)


def as_float32(x):
    return x.astype('float32')


@pytest.mark.parametrize('transform', [as_strings, as_float32])
def test_reject_coercible_but_non_native_nav_dtype(monkeypatch, transform):
    with pytest.raises(ValueError, match='native NAV.*float64'):
        run(monkeypatch, 'nav', transform)


def test_reject_bool_nav_even_when_its_value_matches_starting_cash(monkeypatch):
    with pytest.raises(ValueError, match='native NAV.*float64'):
        run(monkeypatch, 'nav', as_bool, cash=1.0)


@pytest.mark.parametrize('transform', [as_strings, as_bool, as_float32])
def test_reject_coercible_but_non_native_daily_returns(monkeypatch, transform):
    with pytest.raises(ValueError, match='native returns.*float64'):
        run(monkeypatch, 'returns', transform)


@pytest.mark.parametrize('transform', [as_strings, as_bool, as_float32])
def test_reject_coercible_but_non_native_held_shares(monkeypatch, transform):
    with pytest.raises(ValueError, match='native assets.*float64'):
        run(monkeypatch, 'assets', transform)


def test_reject_series_subclass_with_forged_float_conversion(monkeypatch):
    with pytest.raises(ValueError, match='native NAV.*float64'):
        run(monkeypatch, 'nav', lambda x: ForgedSeries(['1000'] * len(x), index=x.index))


def test_reject_asset_subclass_with_forged_float_conversion(monkeypatch):
    with pytest.raises(ValueError, match='native assets.*float64'):
        run(monkeypatch, 'assets', lambda x: ForgedDataFrame({'SPY': ['0'] * len(x)}, index=x.index))


def test_native_float64_series_and_frames_still_work(monkeypatch):
    report = run(monkeypatch)
    assert report['stats']['n_orders'] == 0
    assert report['broker_execution_allowed'] is False


def test_single_column_float64_nav_dataframe_still_accepted(monkeypatch):
    report = run(monkeypatch, 'nav', lambda x: x.to_frame('portfolio'))
    assert report['stats']['n_orders'] == 0
