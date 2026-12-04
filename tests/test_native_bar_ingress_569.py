"""Source-exact ``bars_from_frame`` receipt isolation using a fake native API.

The local mock is deliberately *not* NautilusTrader: only this adapter's data
contract is tested; no simulated matching, executions or cash accounting.
"""
from __future__ import annotations

from decimal import Decimal
import sys
import types

import pandas as pd
import pytest
from reflexive.research import nautilus as m


@pytest.fixture(autouse=True)
def fake_native(monkeypatch):
    def module(name, **attributes):
        obj = types.ModuleType(name)
        obj.__dict__.update(attributes)
        obj.__path__ = []
        monkeypatch.setitem(sys.modules, name, obj)

    class Price:
        @staticmethod
        def from_str(value):
            return Decimal(value)

    class Quantity:
        @staticmethod
        def from_str(value):
            return Decimal(value)

    class Bar:
        def __init__(self, bar_type, opening, high, low, closing, volume,
                     ts_event, ts_init):
            self.bar_type = bar_type
            self.open = opening
            self.high = high
            self.low = low
            self.close = closing
            self.volume = volume
            self.ts_event = ts_event
            self.ts_init = ts_init

    module('nautilus_trader')
    module('nautilus_trader.model')
    module('nautilus_trader.model.data', Bar=Bar,
           BarSpecification=lambda *x: x, BarType=lambda *x: x)
    module('nautilus_trader.model.enums', BarAggregation=types.SimpleNamespace(DAY='DAY'),
           PriceType=types.SimpleNamespace(LAST='LAST'))
    module('nautilus_trader.model.identifiers', InstrumentId=lambda *x: x,
           Symbol=lambda x: x, Venue=lambda x: x)
    module('nautilus_trader.model.objects', Price=Price, Quantity=Quantity)


def inputs():
    index = pd.date_range('2026-03-02', periods=2, freq='B', tz='UTC')
    close = pd.Series([100.00, 101.00], index=index, name='SPY')
    ohlc = {
        'Open': pd.DataFrame({'SPY': [99.00, 100.00]}, index=index),
        'High': pd.DataFrame({'SPY': [103.00, 105.00]}, index=index),
        'Low': pd.DataFrame({'SPY': [98.00, 99.00]}, index=index),
        'Close': pd.DataFrame({'SPY': [100.00, 101.00]}, index=index),
    }
    volume = pd.Series([23.0, 24.0], index=index)
    return close, ohlc, volume


def test_baseline_full_ohlcv_native_bar_fixture():
    close, ohlc, vol = inputs()
    bars = m.bars_from_frame('SPY', close, ohlc, vol)
    assert [(b.open,b.high,b.low,b.close,b.volume) for b in bars] == [
        (Decimal('99.00'), Decimal('103.00'), Decimal('98.00'),
         Decimal('100.00'), Decimal('23')),
        (Decimal('100.00'), Decimal('105.00'), Decimal('99.00'),
         Decimal('101.00'), Decimal('24'))]
    assert bars[0].ts_init == int(close.index[0].value)


def test_baseline_synthetic_flat_bar_does_not_fake_volume():
    close, _, _ = inputs()
    bars = m.bars_from_frame('SPY', close)
    assert bars[0].close == bars[0].open == Decimal('100.00')
    assert bars[0].volume == 0


def test_late_caller_close_mutation_cannot_change_emitted_bar(monkeypatch):
    close, ohlc, volume = inputs()
    original = m._validated_native_bar_inputs
    def mutate(*args, **kwargs):
        result = original(*args, **kwargs)
        close.loc[close.index[0]] = 1000.00
        return result
    monkeypatch.setattr(m, '_validated_native_bar_inputs', mutate)
    bars = m.bars_from_frame('SPY', close, ohlc, volume)
    assert bars[0].close == Decimal('100.00')
    assert close.iloc[0] == 1000.00


def test_late_caller_ohlc_mutation_cannot_change_emitted_high(monkeypatch):
    close, ohlc, volume = inputs()
    original = m._validated_native_bar_inputs
    def mutate(*args, **kwargs):
        result = original(*args, **kwargs)
        ohlc['High'].loc[close.index[0], 'SPY'] = 900.00
        return result
    monkeypatch.setattr(m, '_validated_native_bar_inputs', mutate)
    bars = m.bars_from_frame('SPY', close, ohlc, volume)
    assert bars[0].high == Decimal('103.00')
    assert ohlc['High'].iloc[0,0] == 900.00


def test_late_caller_volume_mutation_cannot_change_emitted_volume(monkeypatch):
    close, ohlc, volume = inputs()
    original = m._validated_native_bar_inputs
    def mutate(*args, **kwargs):
        result = original(*args, **kwargs)
        volume.loc[volume.index[0]] = 9999.00
        return result
    monkeypatch.setattr(m, '_validated_native_bar_inputs', mutate)
    bars = m.bars_from_frame('SPY', close, ohlc, volume)
    assert bars[0].volume == Decimal('23')
    assert volume.iloc[0] == 9999.00


class ForgedClose(pd.Series):
    @property
    def _constructor(self):
        return ForgedClose

    def items(self):
        for date, price in super().items():
            yield date, price + 500.0


class ForgedOHLC(pd.DataFrame):
    @property
    def _constructor(self):
        return ForgedOHLC

    def copy(self, deep=True):
        raise AssertionError('forged DataFrame copy must never run')


class ForgedVolume(pd.Series):
    @property
    def _constructor(self):
        return ForgedVolume

    def copy(self, deep=True):
        raise AssertionError('forged volume copy must never run')


class ForgedOHLCMap(dict):
    def items(self):
        raise AssertionError('forged OHLC mapping iteration must never run')


@pytest.mark.parametrize('which', ['close', 'ohlc', 'volume', 'map'])
def test_forbid_forged_source_subclasses_before_copy(which):
    close, ohlc, volume = inputs()
    if which == 'close':
        close = ForgedClose(close)
    elif which == 'ohlc':
        ohlc['High'] = ForgedOHLC(ohlc['High'])
    elif which == 'volume':
        volume = ForgedVolume(volume)
    else:
        ohlc = ForgedOHLCMap(ohlc)
    with pytest.raises(TypeError, match='plain'):
        m.bars_from_frame('SPY', close, ohlc, volume)


def test_bound_oversized_series_before_native_bar_iteration():
    close, _, _ = inputs()
    close = pd.Series(100.0, index=pd.date_range('1900-01-01', periods=20_001, freq='B', tz='UTC'))
    with pytest.raises(ValueError, match='reviewed bounds'):
        m.bars_from_frame('SPY', close)


def test_bound_wide_panel_before_deep_copy():
    close, ohlc, volume = inputs()
    ohlc['High'] = pd.DataFrame({f'A{k}':[102.0, 103.0] for k in range(257)}, index=close.index)
    ohlc['High']['SPY'] = [103.0,105.0]
    with pytest.raises(ValueError, match='reviewed bounds'):
        m.bars_from_frame('SPY', close, ohlc, volume)


def test_original_invalid_source_close_still_fails():
    close, ohlc, volume = inputs()
    close.iloc[0] = 100.01
    with pytest.raises(ValueError, match='differs from marks'):
        m.bars_from_frame('SPY', close, ohlc, volume)


def test_explicit_fractional_source_volume_floored_as_model_not_evidence():
    close, ohlc, volume = inputs()
    volume.iloc[0] = 23.9
    assert m.bars_from_frame('SPY', close, ohlc, volume)[0].volume == 23
