"""Direct Nautilus v1 bar boundary must match run-level EOD session invariants.

Uses the byte-exact source validator and bar-constructor functions, with a
mocked Nautilus Bar API; not native broker or vendor source attestation.
"""
from __future__ import annotations

import pandas as pd
import pytest

# Importing the fixture registers the shared fake native API for this module.
from test_native_bar_ingress_569 import fake_native as shared_fake_native  # noqa: F401

from reflexive.research import nautilus as m


def source(*timestamps, zone='UTC'):
    idx = pd.DatetimeIndex([pd.Timestamp(t, tz=zone) for t in timestamps])
    return pd.Series([100.0 + n for n in range(len(idx))], index=idx, name='SPY')


@pytest.mark.parametrize('times', [
    ('2026-03-02 20:00', '2026-03-02 21:00'),
    ('2026-03-02 09:30', '2026-03-02 21:00'),
    ('2026-03-02 20:00', '2026-03-02 20:01'),
])
def test_direct_validator_rejects_two_bars_same_utc_session(times):
    close = source(*times)
    with pytest.raises(ValueError, match='one.*UTC.*session'):
        m._validated_native_bar_inputs('SPY', close, None, None)


def test_native_bar_constructor_rejects_two_same_session_events(fake_native):
    close = source('2026-03-02 20:00', '2026-03-02 21:00')
    with pytest.raises(ValueError, match='one.*UTC.*session'):
        m.bars_from_frame('SPY', close)


def test_direct_validator_rejects_two_ny_local_events_same_utc_session():
    close = source('2026-01-05 15:00', '2026-01-05 16:00', zone='America/New_York')
    with pytest.raises(ValueError, match='one.*UTC.*session'):
        m._validated_native_bar_inputs('SPY', close, None, None)


@pytest.mark.parametrize('utc_date', ['2026-03-07 21:00', '2026-03-08 21:00'])
def test_direct_validator_refuses_weekend_equity_source(utc_date):
    close = source(utc_date)
    with pytest.raises(ValueError, match='weekend.*venue calendar'):
        m._validated_native_bar_inputs('SPY', close, None, None)


def test_native_bar_constructor_refuses_weekend_source(fake_native):
    close = source('2026-03-07 21:00')
    with pytest.raises(ValueError, match='weekend.*venue calendar'):
        m.bars_from_frame('SPY', close)


def test_ny_friday_night_is_utc_saturday_and_must_fail():
    close = source('2026-01-09 23:00', zone='America/New_York')
    assert close.index[0].tz_convert('UTC').dayofweek == 5
    with pytest.raises(ValueError, match='weekend.*venue calendar'):
        m._validated_native_bar_inputs('SPY', close, None, None)


def test_ny_local_eod_winter_and_summer_dates_are_allowed(fake_native):
    idx = pd.DatetimeIndex([
        pd.Timestamp('2026-01-05 16:00', tz='America/New_York'),
        pd.Timestamp('2026-07-06 16:00', tz='America/New_York'),
    ])
    close = pd.Series([100.0, 101.0], index=idx, name='SPY')
    bars = m.bars_from_frame('SPY', close)
    assert [b.ts_event for b in bars] == [
        pd.Timestamp('2026-01-05T21:00:00Z').value,
        pd.Timestamp('2026-07-06T20:00:00Z').value,
    ]


def test_sparse_weekday_eod_sequence_remains_allowed():
    close = source('2026-03-02 21:00', '2026-03-09 20:00')
    result = m._validated_native_bar_inputs('SPY', close, None, None)
    assert result[0] is close


def test_ohlc_and_nonnegative_source_volume_retained_on_valid_weekdays():
    close = source('2026-03-02 21:00', '2026-03-03 21:00')
    frames = {
        'Open': pd.DataFrame({'SPY': [99.0, 100.0]}, index=close.index),
        'High': pd.DataFrame({'SPY': [102.0, 103.0]}, index=close.index),
        'Low': pd.DataFrame({'SPY': [98.0, 99.0]}, index=close.index),
        'Close': pd.DataFrame({'SPY': close.to_numpy()}, index=close.index),
    }
    volume = pd.Series([23.0, 0.0], index=close.index)
    o, h, l, v = m._validated_native_bar_inputs('SPY', close, frames, volume)
    assert list(o) == [99.0, 100.0]
    assert list(h) == [102.0, 103.0]
    assert list(l) == [98.0, 99.0]
    assert v is volume


def test_naive_source_still_fails_closed():
    close = pd.Series([100.0], index=pd.DatetimeIndex(['2026-03-02 16:00']))
    with pytest.raises(ValueError, match='timezone-aware'):
        m._validated_native_bar_inputs('SPY', close, None, None)
