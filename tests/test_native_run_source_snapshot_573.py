"""Run-boundary source input isolation for the original Nautilus v1 adapter.

These tests stop just before the optional native engine import. They test the
real source-exact run preflight prefix and real existing source validators,
NOT NautilusTrader event execution, costs or settlement.
"""
from __future__ import annotations

import pandas as pd
import pytest

from reflexive.research import nautilus as m


def inputs():
    ix = pd.date_range('2026-03-02T21:00:00Z', periods=3, freq='B')
    close = pd.DataFrame({'SPY': [100.0, 101.0, 102.0]}, index=ix)
    weights = pd.DataFrame({'SPY': [0.0, .25]}, index=ix[:2])
    ohlc = {
        'Open': pd.DataFrame({'SPY': [99., 100., 101.]}, index=ix),
        'High': pd.DataFrame({'SPY': [103., 104., 105.]}, index=ix),
        'Low': pd.DataFrame({'SPY': [98., 99., 100.]}, index=ix),
        'Close': close.copy(deep=True),
    }
    volume = pd.DataFrame({'SPY': [23., 24., 25.]}, index=ix)
    return close, weights, ohlc, volume


def run(*args):
    with pytest.raises(RuntimeError, match='STOP_AT_NATIVE_ENGINE_IMPORT'):
        m.run_nautilus_backtest(*args, starting_balance=1000., cost_bps=5.)


def test_baseline_passes_original_preflight_into_native_gate():
    run(*inputs())


def tracked(monkeypatch, *, change, expected):
    close, weights, ohlc, volume = inputs()
    actual_validate = m._validate_inputs
    actual_source = m._validated_native_bar_inputs
    seen = []

    def validate_then_edit(c, w, **kw):
        actual_validate(c, w, **kw)
        if change == 'close':
            close.iloc[0, 0] = 1000.0
        elif change == 'ohlc':
            ohlc['High'].iloc[0, 0] = 900.0
        elif change == 'volume':
            volume.iloc[0, 0] = 9999.0
        elif change == 'calendar':
            close.index = close.index + pd.Timedelta(hours=1)

    def source_observation(ticker, source_close, panels, source_volume):
        seen.append({
            'close': source_close.iloc[0],
            'high': panels['High'].iloc[0, 0],
            'volume': source_volume.iloc[0],
            'first_event': source_close.index[0],
        })
        return actual_source(ticker, source_close, panels, source_volume)

    monkeypatch.setattr(m, '_validate_inputs', validate_then_edit)
    monkeypatch.setattr(m, '_validated_native_bar_inputs', source_observation)
    run(close, weights, ohlc, volume)
    assert len(seen) == 1
    assert seen[0][{'ohlc': 'high', 'calendar': 'first_event'}.get(change, change)] == expected


@pytest.mark.parametrize('change,expected', [
    ('close', 100.0),
    ('ohlc', 103.0),
    ('volume', 23.0),
    ('calendar', pd.Timestamp('2026-03-02T21:00:00Z')),
])
def test_external_mutation_after_preflight_cannot_rewrite_native_run_source(monkeypatch, change, expected):
    tracked(monkeypatch, change=change, expected=expected)


class ForgedFrame(pd.DataFrame):
    @property
    def _constructor(self):
        return ForgedFrame

    def dropna(self, *args, **kwargs):
        raise AssertionError('hostile DataFrame dropna must not run')


class ForgedMap(dict):
    def values(self):
        raise AssertionError('hostile OHLC map values must not run')


@pytest.mark.parametrize('part', ['close', 'weights', 'ohlc', 'volume'])
def test_reject_forged_full_run_source_containers_before_untrusted_methods(part):
    close, weights, ohlc, volume = inputs()
    if part == 'close':
        close = ForgedFrame(close)
    elif part == 'weights':
        weights = ForgedFrame(weights)
    elif part == 'ohlc':
        ohlc = ForgedMap(ohlc)
    else:
        volume = ForgedFrame(volume)
    with pytest.raises(TypeError, match='plain'):
        m.run_nautilus_backtest(close, weights, ohlc, volume)


def test_reject_huge_original_source_before_copy_and_validation():
    close, weights, _, _ = inputs()
    large = pd.date_range('1950-01-02T21:00:00Z', periods=20001, freq='B')
    close = pd.DataFrame({'SPY': 100.}, index=large)
    with pytest.raises(ValueError, match='reviewed bounds'):
        m.run_nautilus_backtest(close, weights)


def test_original_unfunded_position_still_fails_closed():
    close, weights, _, _ = inputs()
    weights.iloc[1, 0] = 1.5
    with pytest.raises(ValueError, match='long-only'):
        m.run_nautilus_backtest(close, weights)


def test_original_naive_close_still_fails_closed():
    close, weights, _, _ = inputs()
    close.index = close.index.tz_localize(None)
    weights.index = weights.index.tz_localize(None)
    with pytest.raises(ValueError, match='timezone-aware'):
        m.run_nautilus_backtest(close, weights)


def test_too_many_ohlc_panels_rejected_as_resource_violation_before_copy():
    close, weights, ohlc, volume = inputs()
    for k in range(13):
        ohlc[f'EXTRA_{k}'] = close.copy(deep=True)
    assert len(ohlc) == 17
    with pytest.raises(ValueError, match='reviewed bounds'):
        m.run_nautilus_backtest(close, weights, ohlc, volume)


def test_all_nan_warmup_weight_is_still_no_signal_after_snapshot():
    close, weights, ohlc, volume = inputs()
    weights.iloc[0, 0] = float('nan')
    run(close, weights, ohlc, volume)
