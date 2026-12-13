"""Model-only source-close identity, before any optional engine import."""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.nautilus import _validated_native_bar_inputs


@pytest.mark.parametrize('canonical,supplied', [
    (100_000_000.0, 100_000_000.01),
    (100_000_000.0, 99_999_999.95),
    (100.0, np.nextafter(100.0, np.inf)),
    (100.0, np.nextafter(100.0, -np.inf)),
])
def test_different_source_close_cannot_be_tolerated(canonical, supplied):
    index = pd.bdate_range('2026-11-02', periods=2, tz='UTC')
    close = pd.Series([canonical, canonical], index=index, name='SPY')
    ohlc = {key: close.to_frame().copy() for key in ('Open', 'High', 'Low', 'Close')}
    ohlc['Close'].iloc[1, 0] = supplied
    ohlc['High'].iloc[1, 0] = max(canonical, supplied)
    ohlc['Low'].iloc[1, 0] = min(canonical, supplied)
    with pytest.raises(ValueError, match='close differs from marks'):
        _validated_native_bar_inputs('SPY', close, ohlc, None)


@pytest.mark.parametrize('canonical', [100, 100.25, 100_000_000.01])
def test_equal_source_close_retains_ohlc_and_volume(canonical):
    index = pd.bdate_range('2026-11-02', periods=2, tz='UTC')
    close = pd.Series([canonical, canonical], index=index, name='SPY')
    ohlc = {key: close.astype(float).to_frame() for key in ('Open', 'High', 'Low', 'Close')}
    volume = pd.Series([0, 100], index=index, name='SPY')
    o, h, l, v = _validated_native_bar_inputs('SPY', close, ohlc, volume)
    pd.testing.assert_series_equal(o, ohlc['Open']['SPY'])
    pd.testing.assert_series_equal(h, ohlc['High']['SPY'])
    pd.testing.assert_series_equal(l, ohlc['Low']['SPY'])
    assert v is volume


def test_close_only_mode_unchanged():
    index = pd.bdate_range('2026-11-02', periods=2, tz='UTC')
    close = pd.Series([100.0, 101.0], index=index, name='SPY')
    o, h, l, v = _validated_native_bar_inputs('SPY', close, None, None)
    assert o is h is l is close and v is None
