"""Never trust source or native DatetimeIndex subclass equality metadata.

Full run adapter uses a controlled modeled Portfolio; not native vectorbt E2E.
"""
import pandas as pd
import pytest

from reflexive.research.vectorbt_engine import _validate
from test_vectorbt_native_telemetry_ingress_611 import run


class ForgedIndex(pd.DatetimeIndex):
    def equals(self, other):
        return True


def _forge_clock(frame, hours=0):
    changed = frame.copy(deep=True)
    changed.index = ForgedIndex(frame.index + pd.Timedelta(hours=hours))
    assert type(changed.index) is ForgedIndex
    return changed


@pytest.mark.parametrize('field', ['nav', 'returns', 'assets'])
def test_reject_forged_native_clock_even_with_real_timestamp_values(monkeypatch, field):
    with pytest.raises(ValueError, match='native.*plain DatetimeIndex'):
        run(monkeypatch, field, lambda x: _forge_clock(x))


@pytest.mark.parametrize('field', ['nav', 'returns', 'assets'])
def test_reject_forged_native_clock_even_if_equals_lies_about_shift(monkeypatch, field):
    with pytest.raises(ValueError, match='native.*plain DatetimeIndex'):
        run(monkeypatch, field, lambda x: _forge_clock(x, hours=3))


def _source_frames():
    dates = pd.date_range('2026-01-05T21:00:00Z', periods=4, freq='B')
    close = pd.DataFrame({'SPY': [100., 101., 102., 103.]}, index=dates)
    weights = pd.DataFrame({'SPY': [0., .5]}, index=dates[:2])
    return close, weights


@pytest.mark.parametrize('target', [False, True])
def test_reject_source_or_target_clock_subclass_before_eod_validation(target):
    close, weights = _source_frames()
    if target:
        weights = _forge_clock(weights)
    else:
        close = _forge_clock(close)
    with pytest.raises(ValueError, match='plain.*DatetimeIndex'):
        _validate(close, weights, cost_bps=5., starting_cash=1000.)


def test_ordinary_plain_source_target_and_native_datetime_clocks_still_work(monkeypatch):
    close, weights = _source_frames()
    assert _validate(close, weights, cost_bps=5., starting_cash=1000.) is None
    assert run(monkeypatch)['stats']['n_orders'] == 0


def test_one_column_plain_native_nav_frame_still_allowed(monkeypatch):
    assert run(monkeypatch, 'nav', lambda s: s.to_frame('portfolio'))['stats']['n_orders'] == 0


def test_real_shifted_native_index_already_rejected(monkeypatch):
    with pytest.raises(ValueError, match='NAV session index differs from source'):
        run(monkeypatch, 'nav', lambda x: x.set_axis(x.index + pd.Timedelta(hours=3)))
