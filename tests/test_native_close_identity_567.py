"""Native source OHLC close must equal canonical EOD close at each observed session."""
from __future__ import annotations

import pandas as pd
import pytest

from reflexive.research.nautilus import _validated_native_bar_inputs


def example(*prices):
    idx = pd.date_range('2026-01-05', periods=len(prices), freq='B', tz='UTC')
    canonical = pd.Series(prices, index=idx, dtype='float64', name='SPY')
    data = {'Open': canonical.to_numpy(copy=True),
            'High': canonical.to_numpy(copy=True) + 1.0,
            'Low': canonical.to_numpy(copy=True) - 1.0,
            'Close': canonical.to_numpy(copy=True)}
    panels = {k: pd.DataFrame({'SPY': vals}, index=idx) for k, vals in data.items()}
    return canonical, panels


@pytest.mark.parametrize('difference', [0.01, 0.05, -0.01, -0.05])
def test_reject_ohlc_close_a_few_cents_away_in_large_price_session(difference):
    close, panels = example(100_000_000.00)
    panels['Close'].iloc[0, 0] += difference
    # Original np.allclose rtol=1e-9 allows up to about USD 0.10 here.
    with pytest.raises(ValueError, match='differs from marks'):
        _validated_native_bar_inputs('SPY', close, panels, None)


def test_reject_single_session_mismatch_in_longer_matched_source():
    close, panels = example(100_000_000.00, 100_000_000.01, 100_000_000.02)
    panels['Close'].iloc[1, 0] = 100_000_000.03
    with pytest.raises(ValueError, match='differs from marks'):
        _validated_native_bar_inputs('SPY', close, panels, None)


def test_identical_cent_source_prices_remain_admissible():
    close, panels = example(100_000_000.00, 100_000_000.01)
    opened, high, low, _ = _validated_native_bar_inputs('SPY', close, panels, None)
    assert opened.equals(panels['Open']['SPY'])
    assert high.equals(panels['High']['SPY'])
    assert low.equals(panels['Low']['SPY'])


def test_numeric_int_close_equal_to_source_float_close_still_valid():
    close, panels = example(1000.0)
    close = close.astype('int64')
    _validated_native_bar_inputs('SPY', close, panels, None)


def test_true_one_cent_mismatch_on_small_price_still_rejected():
    close, panels = example(100.00)
    panels['Close'].iloc[0, 0] = 100.01
    with pytest.raises(ValueError, match='differs from marks'):
        _validated_native_bar_inputs('SPY', close, panels, None)


def test_ohlc_high_below_true_close_still_rejected():
    close, panels = example(100.00)
    panels['High'].iloc[0, 0] = 99.00
    with pytest.raises(ValueError, match='high/low'):
        _validated_native_bar_inputs('SPY', close, panels, None)
