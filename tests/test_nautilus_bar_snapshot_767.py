"""V2 adapter source snapshots, with a fake bar API; no native engine claims."""
import sys
from decimal import Decimal
from types import ModuleType, SimpleNamespace

import pandas as pd
import pytest

from reflexive.research import nautilus as m


@pytest.fixture(autouse=True)
def fake_bar_api(monkeypatch):
    package = ModuleType('nautilus_trader')
    package.__path__ = []
    model = ModuleType('nautilus_trader.model')
    model.Bar = SimpleNamespace
    model.BarType = SimpleNamespace(from_str=str)
    model.Price = SimpleNamespace(from_str=Decimal)
    model.Quantity = SimpleNamespace(from_int=int)
    monkeypatch.setitem(sys.modules, 'nautilus_trader', package)
    monkeypatch.setitem(sys.modules, 'nautilus_trader.model', model)


def inputs():
    index = pd.bdate_range('2026-11-02', periods=2, tz='UTC')
    close = pd.Series([100.0, 101.0], index=index, name='SPY')
    ohlc = {key: close.to_frame().copy() for key in ('Open', 'High', 'Low', 'Close')}
    ohlc['High'] += 2
    ohlc['Low'] -= 2
    volume = pd.Series([23.0, 24.0], index=index)
    return close, ohlc, volume


@pytest.mark.parametrize('field,expected', [('close', 100), ('high', 102), ('volume', 23)])
def test_late_source_mutation_cannot_reprice_bar(monkeypatch, field, expected):
    close, ohlc, volume = inputs()
    original = m._validated_native_bar_inputs

    def mutate(*args, **kwargs):
        result = original(*args, **kwargs)
        if field == 'close':
            close.iloc[0] = 1000
        elif field == 'high':
            ohlc['High'].iloc[0, 0] = 900
        else:
            volume.iloc[0] = 9999
        return result

    monkeypatch.setattr(m, '_validated_native_bar_inputs', mutate)
    bars = m.bars_from_frame('SPY', close, ohlc, volume)
    assert getattr(bars[0], field) == expected


class ForgedSeries(pd.Series):
    def items(self):
        raise AssertionError('untrusted iteration')

    def copy(self, deep=True):
        raise AssertionError('untrusted copy')


class ForgedFrame(pd.DataFrame):
    def copy(self, deep=True):
        raise AssertionError('untrusted copy')


class ForgedMap(dict):
    def items(self):
        raise AssertionError('untrusted iteration')


@pytest.mark.parametrize('field', ['close', 'volume', 'panel', 'map'])
def test_nonplain_source_rejected(field):
    close, ohlc, volume = inputs()
    if field == 'close':
        close = ForgedSeries(close)
    elif field == 'volume':
        volume = ForgedSeries(volume)
    elif field == 'panel':
        ohlc['High'] = ForgedFrame(ohlc['High'])
    else:
        ohlc = ForgedMap(ohlc)
    with pytest.raises(TypeError, match='plain'):
        m.bars_from_frame('SPY', close, ohlc, volume)


@pytest.mark.parametrize('field', ['close', 'volume', 'width', 'panels', 'cells'])
def test_source_bounds_before_copy(field):
    close, ohlc, volume = inputs()
    if field in ('close', 'volume'):
        index = pd.bdate_range('1900-01-01', periods=20_001, tz='UTC')
        large = pd.Series(100.0, index=index)
        if field == 'close':
            close, ohlc, volume = large, None, None
        else:
            volume = large
    elif field == 'width':
        ohlc['High'] = pd.DataFrame(102.0, index=close.index,
                                    columns=['SPY'] + list(range(256)))
    elif field == 'panels':
        ohlc.update({str(i): ohlc['Close'] for i in range(13)})
    else:
        ohlc['High'] = pd.DataFrame(102.0, index=range(10_000), columns=range(201))
    with pytest.raises(ValueError, match='reviewed bounds'):
        m.bars_from_frame('SPY', close, ohlc, volume)


def test_valid_ohlcv_and_fractional_capacity_policy_unchanged():
    close, ohlc, volume = inputs()
    volume.iloc[0] = 23.9
    bar = m.bars_from_frame('SPY', close, ohlc, volume)[0]
    assert (bar.open, bar.high, bar.low, bar.close, bar.volume) == (100, 102, 98, 100, 23)
    assert bar.ts_event == bar.ts_init == close.index[0].value


def test_unknown_zero_and_explicit_assumed_volume_remain_distinct():
    close, _, volume = inputs()
    assert m.bars_from_frame('SPY', close)[0].volume == 0
    assert m.bars_from_frame('SPY', close, volume=volume * 0)[0].volume == 0
    assert m.bars_from_frame('SPY', close, assumed_volume_per_bar=10)[0].volume == 10
    with pytest.raises(ValueError, match='override'):
        m.bars_from_frame('SPY', close, volume=volume, assumed_volume_per_bar=10)
