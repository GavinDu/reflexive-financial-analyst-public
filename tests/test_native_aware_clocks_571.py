"""Require an absolute observed time basis at Nautilus research decision and bar ingress.

These tests execute source-exact original production preflight functions. An
unambiguous timezone-aware instant is necessary but not evidence of when a
vendor first made a market bar available, nor proof of executable fills.
"""
from __future__ import annotations

import pandas as pd
import pytest

# Importing the fixture registers the shared fake native API for this module.
from test_native_bar_ingress_569 import fake_native as shared_fake_native  # noqa: F401

from reflexive.research import nautilus as m


def close_prices(*, zone='UTC', clock='16:00'):
    dates = pd.date_range('2026-03-02', periods=3, freq='B')
    dates = dates + pd.Timedelta(hours=int(clock.split(':')[0]), minutes=int(clock.split(':')[1]))
    if zone is not None:
        dates = dates.tz_localize(zone)
    return pd.DataFrame({'SPY': [100., 101., 102.]}, index=dates)


def weight_targets(close):
    return pd.DataFrame({'SPY': [0.0, 0.5]}, index=close.index[[0, 1]])


def validate(close, weights):
    return m._validate_inputs(close, weights, starting_balance=1000.0, cost_bps=5.0)


@pytest.mark.parametrize('clock', ['00:00', '16:00', '21:00'])
def test_reject_naive_eod_source_and_targets_at_run_boundary(clock):
    close = close_prices(zone=None, clock=clock)
    with pytest.raises(ValueError, match='aware|timezone|UTC'):
        validate(close, weight_targets(close))


def test_reject_naive_bar_source_before_any_native_import():
    close = close_prices(zone=None)['SPY']
    with pytest.raises(ValueError, match='aware|timezone|UTC'):
        m._validated_native_bar_inputs('SPY', close, None, None)


def test_reject_naive_source_in_bar_constructor_even_when_native_modules_mocked():
    close = close_prices(zone=None)['SPY']
    with pytest.raises(ValueError, match='aware|timezone|UTC'):
        m.bars_from_frame('SPY', close)


def test_aware_eastern_eod_and_target_clocks_are_preserved():
    close = close_prices(zone='America/New_York')
    assert validate(close, weight_targets(close)) is None
    values, _, _, _ = m._validated_native_bar_inputs('SPY', close['SPY'], None, None)
    assert values.index[0] == pd.Timestamp('2026-03-02T21:00:00Z')


def test_aware_utc_eod_and_target_clocks_are_preserved():
    close = close_prices(zone='UTC', clock='21:00')
    assert validate(close, weight_targets(close)) is None
    assert m._ns(close.index[0]) == pd.Timestamp('2026-03-02T21:00:00Z').value


def test_timezone_aware_market_bar_keeps_true_utc_ns_with_mocked_native(fake_native):
    close = close_prices(zone='America/New_York')['SPY']
    bars = m.bars_from_frame('SPY', close)
    assert bars[0].ts_event == pd.Timestamp('2026-03-02T21:00:00Z').value
    assert bars[0].close == 100


def test_timezone_aware_ohlc_and_volume_are_accepted():
    close = close_prices(zone='UTC', clock='21:00')['SPY']
    frames = {k: pd.DataFrame({'SPY': [v] * 3}, index=close.index)
              for k, v in {'Open': 100., 'High': 104., 'Low': 99., 'Close': 100.}.items()}
    frames['Close']['SPY'] = close
    frames['High']['SPY'] = close + 2
    frames['Low']['SPY'] = close - 2
    frames['Open']['SPY'] = close
    vol = pd.Series([50., 40., 30.], index=close.index)
    actual = m._validated_native_bar_inputs('SPY', close, frames, vol)
    assert actual[3] is vol


def test_source_calendar_duplicate_utc_session_still_fails_closed():
    close = close_prices(zone='UTC', clock='21:00')
    close.index = pd.DatetimeIndex([pd.Timestamp('2026-03-02T20:00:00Z'),
                                    pd.Timestamp('2026-03-02T21:00:00Z'),
                                    pd.Timestamp('2026-03-03T21:00:00Z')])
    with pytest.raises(ValueError, match='one actionable bar'):
        validate(close, weight_targets(close))


def test_utc_weekend_equity_bar_still_fails_closed():
    close = close_prices(zone='UTC', clock='21:00')
    close.index = pd.date_range('2026-03-06T21:00:00Z', periods=3, freq='D')
    with pytest.raises(ValueError, match='weekend'):
        validate(close, weight_targets(close))


def test_invalid_long_only_weight_still_fails_closed():
    close = close_prices(zone='UTC', clock='21:00')
    weights = weight_targets(close)
    weights.iloc[1, 0] = 1.1
    with pytest.raises(ValueError, match='long-only'):
        validate(close, weights)


def test_direct_session_normalizer_refuses_timezone_naive_index():
    naive = pd.date_range('2026-03-02', periods=3, freq='B')
    with pytest.raises(ValueError, match='aware|timezone|UTC'):
        m._utc_session_days(naive)


def test_direct_timestamp_to_ns_refuses_naive_datetime():
    with pytest.raises(ValueError, match='aware|timezone|UTC'):
        m._ns(pd.Timestamp('2026-03-02T16:00:00'))


def test_direct_timestamp_to_ns_converts_summer_eastern_close_correctly():
    ny = pd.Timestamp('2026-07-06 16:00:00', tz='America/New_York')
    assert m._ns(ny) == pd.Timestamp('2026-07-06T20:00:00Z').value


def test_mixed_aware_and_naive_source_target_clocks_fail_closed():
    close = close_prices(zone='America/New_York')
    targets = weight_targets(close)
    targets.index = targets.index.tz_localize(None)
    with pytest.raises(ValueError):
        validate(close, targets)
