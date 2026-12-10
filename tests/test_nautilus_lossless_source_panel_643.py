"""Nautilus EOD cash/source clock audit: never round source-close evidence."""

import numpy as np
import pandas as pd
import pytest

from reflexive.research.native_execution_events import (
    audit_native_execution_panel_clocks,
)

DATES = pd.date_range('2026-11-16 21:00', periods=3, freq='D', tz='UTC')


def marks(values, *, asset='SPY'):
    return pd.DataFrame({asset: values}, index=DATES)


def event(timestamp=None, *, instrument='SPY.SIM'):
    timestamp = DATES[1] if timestamp is None else timestamp
    return pd.DataFrame([{'ts_event': timestamp, 'ts_init': timestamp,
                         'instrument_id': instrument, 'event_id': 'E1'}])


@pytest.mark.parametrize('n', [
    2**53 + 1, 2**53 + 3, 2**54 + 1,
    2**63 - 1, 2**63 + 1, 2**64 - 1,
])
def test_nonlossless_integer_source_prices_rejected(n):
    close = marks([n, n, n])
    with pytest.raises(ValueError, match='lossless|source prices'):
        audit_native_execution_panel_clocks(event(), close)


@pytest.mark.parametrize('word', [
    '1.0000000000000001', '1.0000000000000002',
    '100.00000000000001', '10000000000000000.1',
])
def test_extended_float_rounding_never_becomes_observed_close(word):
    observed = np.longdouble(word)
    if observed == np.longdouble(float(observed)):
        pytest.fail('this Python3.13 x86_64 build must expose extended precision')
    close = marks(np.array([observed] * 3, dtype=np.longdouble))
    with pytest.raises(ValueError, match='lossless|source prices'):
        audit_native_execution_panel_clocks(event(), close)


@pytest.mark.parametrize('valid', [
    1, 100, 2**53 - 1, 2**53, 2**54,
])
def test_exact_integer_source_marks_remain_valid(valid):
    close = marks([valid] * 3)
    audit = audit_native_execution_panel_clocks(event(), close)
    assert audit['SPY']['status'] == 'MODEL_ONLY_SOURCE_CLOCK_MATCH'
    assert audit['SPY']['broker_execution_allowed'] is False


def test_exact_float64_and_float32_marks_remain_valid():
    close = marks(np.array([1.0, 1.125, 1.25], dtype=np.float32))
    assert audit_native_execution_panel_clocks(event(), close)['SPY']['exact_local_eod_event_clocks'] == 1
    close64 = marks(np.array([1.01, 1.02, 1.03], dtype=np.float64))
    assert audit_native_execution_panel_clocks(event(), close64)['SPY']['status'] == 'MODEL_ONLY_SOURCE_CLOCK_MATCH'


def test_exact_extended_float_remains_valid():
    close = marks(np.array([np.longdouble('1.5')] * 3, dtype=np.longdouble))
    assert audit_native_execution_panel_clocks(event(), close)['SPY']['status'] == 'MODEL_ONLY_SOURCE_CLOCK_MATCH'


def test_empty_execution_does_not_skip_source_fidelity_check():
    close = marks([2**53 + 1] * 3)
    with pytest.raises(ValueError, match='lossless|source prices'):
        audit_native_execution_panel_clocks(pd.DataFrame(), close)


def test_multiple_asset_panels_check_every_column():
    close = pd.DataFrame({'SPY': [100, 101, 102],
                          'QQQ': [2**53 + 1] * 3}, index=DATES)
    with pytest.raises(ValueError, match='lossless|source prices'):
        audit_native_execution_panel_clocks(event(instrument='SPY.SIM'), close)


def test_zero_negative_missing_and_object_source_remain_invalid():
    for bad in (0., -1., np.nan):
        close = marks([100., bad, 102.])
        with pytest.raises(ValueError, match='source prices incomplete'):
            audit_native_execution_panel_clocks(event(), close)
    with pytest.raises(ValueError, match='source prices must be numeric'):
        audit_native_execution_panel_clocks(event(), marks(['100','101','102']))


def test_valid_source_is_nonmutated_and_intraday_clock_inconclusive():
    close = marks([100., 101., 102.])
    saved = close.copy(deep=True)
    late = DATES[1] + pd.Timedelta(seconds=1)
    result = audit_native_execution_panel_clocks(event(late), close)
    assert result['SPY']['status'] == 'INCONCLUSIVE_UNMAPPED_EXECUTION_CLOCK'
    pd.testing.assert_frame_equal(saved, close)
