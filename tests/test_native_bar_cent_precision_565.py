"""Source-exact bar price representability checks against real upstream helper."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.nautilus import _validated_native_bar_inputs


def marks(*values):
    idx = pd.DatetimeIndex(pd.date_range('2026-02-02', periods=len(values), freq='B', tz='UTC'))
    return pd.Series(list(values), index=idx, name='SPY')


def panels(close, *, change=None, value=None):
    original = close.to_numpy(copy=True)
    data = {
        'Open': original.copy(),
        'High': original + 1,
        'Low': original - 1,
        'Close': original.copy(),
    }
    if change:
        data[change][0] = value
        if change == 'Open':
            data['High'][0] = max(data['High'][0], value + 1)
            data['Low'][0] = min(data['Low'][0], value - 1)
        elif change == 'High':
            data['High'][0] = max(value, data['Open'][0], data['Close'][0])
        elif change == 'Low':
            data['Low'][0] = min(value, data['Open'][0], data['Close'][0])
    return {key: pd.DataFrame({'SPY': val}, index=close.index) for key, val in data.items()}


def test_true_cents_close_remain_identical_for_native_bar():
    close = marks(100.01, 100.99)
    o, h, l, vol = _validated_native_bar_inputs('SPY', close, None, None)
    assert o is close and h is close and l is close and vol is None


@pytest.mark.parametrize('bad_close', [100.001, 100.005, 100.009, 0.004, 100.000001])
def test_reject_source_close_subcent_rounding(bad_close):
    close = marks(bad_close)
    with pytest.raises(ValueError, match='cent|precision|tick'):
        _validated_native_bar_inputs('SPY', close, None, None)


@pytest.mark.parametrize('field,bad_value', [
    ('Open', 100.005), ('High', 101.005), ('Low', 99.005), ('Close', 100.005),
])
def test_reject_source_ohlc_subcent_while_all_raw_high_low_checks_pass(field, bad_value):
    close = marks(100.0)
    source = panels(close, change=field, value=bad_value)
    # Only Close variation also changes input marks to agree with its own close.
    if field == 'Close':
        close.iloc[0] = bad_value
    with pytest.raises(ValueError, match='cent|precision|tick'):
        _validated_native_bar_inputs('SPY', close, source, None)


def test_reject_int_source_price_lossy_as_float64_before_native_bar_emission():
    close = marks(9_007_199_254_740_993)
    with pytest.raises(ValueError, match='cent|precision|tick'):
        _validated_native_bar_inputs('SPY', close, None, None)


def test_valid_ohlc_whole_cent_price_source_unmodified():
    close = marks(100.01, 100.99)
    oh = panels(close)
    o, h, l, vol = _validated_native_bar_inputs('SPY', close, oh, None)
    assert o.equals(oh['Open']['SPY'])
    assert h.equals(oh['High']['SPY'])
    assert l.equals(oh['Low']['SPY'])
    assert vol is None


def test_valid_nonnegative_zero_source_volume_preserved():
    close = marks(100.01)
    volume = pd.Series(np.array([0], dtype='int64'), index=close.index)
    *_, output = _validated_native_bar_inputs('SPY', close, None, volume)
    assert output is volume


def test_missing_ohlc_field_refused():
    close = marks(100.0)
    oh = panels(close)
    del oh['High']
    with pytest.raises(ValueError, match='complete'):
        _validated_native_bar_inputs('SPY', close, oh, None)


def test_invalid_raw_ohlc_range_still_rejected():
    close = marks(100.0)
    oh = panels(close)
    oh['High'].iloc[0, 0] = 99.0
    with pytest.raises(ValueError, match='high/low'):
        _validated_native_bar_inputs('SPY', close, oh, None)


@pytest.mark.parametrize('price', [0.01, 100.1, 100.01, 10_000.0])
def test_native_bar_roundtrip_keeps_representable_dollar_cents(price):
    close = marks(price)
    _validated_native_bar_inputs('SPY', close, None, None)
    assert float(f'{float(close.iloc[0]):.2f}') == float(close.iloc[0])


@pytest.mark.parametrize('price', [np.uint64(2**64 - 1), np.float64(1e-100)])
def test_deny_uint64_precision_collapse_and_subnormal_to_zero(price):
    close = marks(price)
    with pytest.raises(ValueError, match='cent|precision|tick'):
        _validated_native_bar_inputs('SPY', close, None, None)
