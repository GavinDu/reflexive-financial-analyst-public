"""Lossy native price ingress diagnostics, without importing a native engine."""
import pandas as pd
import pytest

from reflexive.research.nautilus import _validated_native_bar_inputs


def series(values, dtype=None):
    return pd.Series(values, dtype=dtype, name='SPY',
                     index=pd.bdate_range('2026-11-02', periods=2, tz='UTC'))


@pytest.mark.parametrize('dtype', ['int64', 'uint64', 'Int64', 'UInt64'])
def test_integer_price_cannot_lose_units_in_binary64(dtype):
    close = series([2**53 + 1, 2**53 + 1], dtype)
    with pytest.raises(ValueError, match='lossy native Close price'):
        _validated_native_bar_inputs('SPY', close, None, None)


@pytest.mark.parametrize('value', [0.004, 0.00001, 0.0000001])
def test_positive_source_cannot_become_native_zero(value):
    close = series([value, 100.0])
    with pytest.raises(ValueError, match='native Close price rounds to zero'):
        _validated_native_bar_inputs('SPY', close, None, None)


@pytest.mark.parametrize('field', ['Open', 'High', 'Low', 'Close'])
def test_every_ohlc_panel_rejects_lossy_integer(field):
    close = series([2**53, 2**53], 'int64')
    ohlc = {key: close.to_frame().copy() for key in ('Open', 'High', 'Low', 'Close')}
    ohlc[field] = series([2**53 + 1, 2**53], 'int64').to_frame()
    with pytest.raises(ValueError, match=f'lossy native {field} price'):
        _validated_native_bar_inputs('SPY', close, ohlc, None)


def test_low_panel_cannot_become_zero():
    close = series([100.0, 100.0])
    ohlc = {key: close.to_frame().copy() for key in ('Open', 'High', 'Low', 'Close')}
    ohlc['Low'] = series([0.004, 100.0]).to_frame()
    with pytest.raises(ValueError, match='native Low price rounds to zero'):
        _validated_native_bar_inputs('SPY', close, ohlc, None)


@pytest.mark.parametrize('value', [0.01, 100.01, 101.12, 2**53])
def test_nonzero_cent_aligned_ingress_preserves_source(value):
    close = series([value, value])
    o, h, low, v = _validated_native_bar_inputs('SPY', close, None, None)
    assert o is h is low is close and v is None
