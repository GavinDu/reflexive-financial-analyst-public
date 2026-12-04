"""Strict native price ticks and explicit synthetic grid; no engine execution."""
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from reflexive.core.state import make_synthetic_bars
from reflexive.research.nautilus import _validated_native_bar_inputs


def test_synthetic_grid_is_explicit_and_shared():
    raw = make_synthetic_bars(years=1, seed=21)
    grid = make_synthetic_bars(years=1, seed=21, equity_cent_grid=True)
    assert grid['close'] is grid['ohlc']['Close']
    assert any(Decimal(str(x)) != Decimal(f'{x:.2f}')
               for x in raw['close']['SPY'])
    pd.testing.assert_frame_equal(raw['volume'], grid['volume'])
    pd.testing.assert_frame_equal(raw['macro'], grid['macro'])
    for key in ('Open', 'High', 'Low', 'Close'):
        frame = grid['ohlc'][key]
        pd.testing.assert_frame_equal(frame, raw['ohlc'][key].round(2))
        assert np.isfinite(frame.to_numpy()).all()
        assert (frame > 0).all().all()
        assert all(Decimal(str(x)) == Decimal(f'{x:.2f}')
                   for x in frame.to_numpy().ravel())
    assert (grid['ohlc']['High'] >= grid['ohlc']['Open']).all().all()
    assert (grid['ohlc']['High'] >= grid['close']).all().all()
    assert (grid['ohlc']['Low'] <= grid['ohlc']['Open']).all().all()
    assert (grid['ohlc']['Low'] <= grid['close']).all().all()
    close = grid['close']['SPY']
    _validated_native_bar_inputs('SPY', close, grid['ohlc'], grid['volume']['SPY'])


@pytest.mark.parametrize('flag', [1, 'yes', None])
def test_synthetic_grid_flag_must_be_explicit_boolean(flag):
    with pytest.raises(ValueError, match='equity_cent_grid'):
        make_synthetic_bars(years=1, equity_cent_grid=flag)


@pytest.mark.parametrize('field,value', [
    ('Open', 100.005), ('High', 101.123456), ('Low', 99.999), ('Close', 100.005),
])
def test_every_price_field_must_match_native_cent_text(field, value):
    index = pd.bdate_range('2026-11-02', periods=2, tz='UTC')
    close = pd.Series([100.0, 100.0], name='SPY', index=index)
    ohlc = {k: close.to_frame().copy() for k in ('Open', 'High', 'Low', 'Close')}
    ohlc['High'] += 2
    ohlc['Low'] -= 2
    ohlc[field].iloc[0, 0] = value
    if field == 'Close':
        close.iloc[0] = value
    with pytest.raises(ValueError, match=f'native {field} cent precision'):
        _validated_native_bar_inputs('SPY', close, ohlc, None)


@pytest.mark.parametrize('value', [100.005, 101.123456])
def test_close_only_fractional_cents_are_refused(value):
    close = pd.Series([value, 100.0], name='SPY',
                      index=pd.bdate_range('2026-11-02', periods=2, tz='UTC'))
    with pytest.raises(ValueError, match='native Close cent precision'):
        _validated_native_bar_inputs('SPY', close, None, None)


def test_cent_grid_default_remains_continuous():
    original = make_synthetic_bars(years=1, seed=21)
    assert any(Decimal(str(x)) != Decimal(f'{x:.2f}')
               for x in original['close']['SPY'])
