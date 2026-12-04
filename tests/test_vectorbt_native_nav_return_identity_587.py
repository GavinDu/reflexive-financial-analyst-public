"""Vectorbt-model self-consistency at the exact original portfolio adapter boundary.

Mocks only the optional vectorbt Portfolio interface and package version.
The complete original RFA run prefix through native NAV and returns checks
is executed. Does NOT attest genuine native engine E2E or broker execution.
"""
from __future__ import annotations

import sys
import types

import numpy as np
import pandas as pd
import pytest

from reflexive.research import vectorbt_engine as m


def frames():
    idx = pd.date_range('2026-01-05T21:00:00Z', periods=4, freq='B')
    close = pd.DataFrame({'SPY': [100., 101., 102., 103.]}, index=idx)
    weights = pd.DataFrame({'SPY': [0., .5]}, index=idx[:2])
    return close, weights


def model_nav(idx):
    return pd.Series([1000., 1002., 1002., 1003.], index=idx, dtype='float64')


def model_returns(nav):
    return pd.Series(np.r_[nav.iloc[0] / 1000. - 1.,
                            nav.to_numpy()[1:] / nav.to_numpy()[:-1] - 1.],
                     index=nav.index)


def fake_engine(monkeypatch, nav=None, ret=None):
    close, weights = frames()
    if nav is None:
        nav = model_nav(close.index)
    if ret is None:
        ret = model_returns(nav)

    class MockPortfolio:
        def value(self):
            return nav

        def returns(self):
            return ret

    class MockPortfolioAPI:
        @staticmethod
        def from_orders(*args, **kwargs):
            assert kwargs['init_cash'] == 1000.
            assert kwargs['fees'] == 0.0005
            return MockPortfolio()

    # Stop the real adapter at the canonical boundary in these native-model
    # unit tests. Do not rely on a local-only harness sentinel or on native
    # portfolio post-processing from another independent feature branch.
    def stop_at_canonical(*args, **kwargs):
        raise RuntimeError('STOP_BEFORE_CANONICAL')
    monkeypatch.setattr(m, 'backtest', stop_at_canonical, raising=False)
    monkeypatch.setattr(m, 'version', lambda name: '1.2.1')
    package = types.ModuleType('vectorbt')
    package.Portfolio = MockPortfolioAPI
    package.__path__ = []
    port = types.ModuleType('vectorbt.portfolio')
    port.__path__ = []
    enums = types.ModuleType('vectorbt.portfolio.enums')
    enums.SizeType = types.SimpleNamespace(TargetPercent='TargetPercent')
    monkeypatch.setitem(sys.modules, 'vectorbt', package)
    monkeypatch.setitem(sys.modules, 'vectorbt.portfolio', port)
    monkeypatch.setitem(sys.modules, 'vectorbt.portfolio.enums', enums)
    return close, weights


def invoke(close, weights):
    return m.run_vectorbt_backtest(close, weights, starting_cash=1000., cost_bps=5.)


def test_consistent_native_nav_return_path_passes_pre_reconciliation(monkeypatch):
    close, weights = fake_engine(monkeypatch)
    with pytest.raises(RuntimeError, match='STOP_BEFORE_CANONICAL'):
        invoke(close, weights)


@pytest.mark.parametrize('row,reported', [(0, .05), (1, 0.), (1, .001), (2, .01), (3, -.01)])
def test_reject_unreconciled_native_return_even_with_valid_nav(monkeypatch, row, reported):
    close, weights = frames()
    nav = model_nav(close.index)
    ret = model_returns(nav)
    ret.iloc[row] = reported
    close, weights = fake_engine(monkeypatch, nav, ret)
    with pytest.raises(ValueError, match='native returns.*NAV|return.*reconcile'):
        invoke(close, weights)


def test_no_synthetic_profit_when_nav_is_flat_and_return_claims_profit(monkeypatch):
    close, weights = frames()
    nav = pd.Series([1000.] * len(close), index=close.index)
    ret = pd.Series([0., 0.05, 0., 0.], index=close.index)
    close, weights = fake_engine(monkeypatch, nav, ret)
    with pytest.raises(ValueError, match='native returns.*NAV|return.*reconcile'):
        invoke(close, weights)


def test_nav_gain_with_reported_zero_returns_rejected(monkeypatch):
    close, weights = frames()
    nav = model_nav(close.index)
    ret = pd.Series([0.] * len(close), index=close.index)
    close, weights = fake_engine(monkeypatch, nav, ret)
    with pytest.raises(ValueError, match='native returns.*NAV|return.*reconcile'):
        invoke(close, weights)


def test_float_rounding_noise_below_documented_tolerance_retained(monkeypatch):
    close, weights = frames()
    nav = model_nav(close.index)
    ret = model_returns(nav)
    ret.iloc[2] += 1e-13
    close, weights = fake_engine(monkeypatch, nav, ret)
    with pytest.raises(RuntimeError, match='STOP_BEFORE_CANONICAL'):
        invoke(close, weights)


def test_mismatched_native_return_label_still_refused(monkeypatch):
    close, weights = frames()
    nav = model_nav(close.index)
    ret = model_returns(nav)
    ret.index = ret.index + pd.Timedelta(hours=1)
    close, weights = fake_engine(monkeypatch, nav, ret)
    with pytest.raises(ValueError, match='return session index'):
        invoke(close, weights)


def test_invalid_native_return_nan_still_refused(monkeypatch):
    close, weights = frames()
    nav = model_nav(close.index)
    ret = model_returns(nav)
    ret.iloc[2] = float('nan')
    close, weights = fake_engine(monkeypatch, nav, ret)
    with pytest.raises(ValueError, match='nonfinite or implausible NAV'):
        invoke(close, weights)


def test_native_nav_must_remain_positive(monkeypatch):
    close, weights = frames()
    nav = model_nav(close.index)
    nav.iloc[2] = 0.
    ret = model_returns(model_nav(close.index))
    close, weights = fake_engine(monkeypatch, nav, ret)
    with pytest.raises(ValueError, match='nonfinite or implausible NAV'):
        invoke(close, weights)


def test_unzoned_source_still_refused_before_native_engine(monkeypatch):
    close, weights = fake_engine(monkeypatch)
    close.index = close.index.tz_localize(None)
    with pytest.raises(ValueError, match='timezone-aware'):
        invoke(close, weights)
