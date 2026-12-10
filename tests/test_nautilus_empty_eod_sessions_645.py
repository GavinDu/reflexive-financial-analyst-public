"""Nautilus modeled EOD source must be auditable even with no executions."""

import numpy as np
import pandas as pd
import pytest

from reflexive.research.native_execution_events import (
    audit_native_execution_panel_clocks,
)


def prices(index):
    return pd.DataFrame({'SPY': [100.0 + n for n in range(len(index))]}, index=index)


def empty_events():
    return pd.DataFrame()


@pytest.mark.parametrize('index', [
    pd.DatetimeIndex(['2026-11-16 16:00', '2026-11-17 16:00']),  # naive
    pd.DatetimeIndex(['2026-11-16 21:00Z', '2026-11-16 21:00Z']),
    pd.DatetimeIndex(['2026-11-16 14:00Z', '2026-11-16 21:00Z']),
    pd.DatetimeIndex(['2026-11-17 21:00Z', '2026-11-16 21:00Z']),
    pd.DatetimeIndex(['2026-11-16 21:00Z', pd.NaT]),
    pd.DatetimeIndex(['2026-11-16 23:59Z', '2026-11-17 00:01Z', '2026-11-17 21:00Z']),
    pd.DatetimeIndex(['2026-11-16 16:30', '2026-11-16 17:00'], tz='America/New_York'),
])
def test_empty_native_report_never_approves_invalid_source_clock(index):
    with pytest.raises(ValueError, match='source|EOD|ordered|UTC|session'):
        audit_native_execution_panel_clocks(empty_events(), prices(index))


@pytest.mark.parametrize('index', [
    pd.DatetimeIndex(['2026-11-16 21:00Z', '2026-11-17 21:00Z']),
    pd.date_range('2026-11-16 16:00', periods=3, freq='D', tz='America/New_York'),
    pd.DatetimeIndex(['2026-03-06 16:00', '2026-03-09 16:00'], tz='America/New_York'),
])
def test_legitimate_eod_source_without_executions_is_valid(index):
    assert audit_native_execution_panel_clocks(empty_events(), prices(index)) == {}


def test_fully_empty_source_remains_invalid():
    with pytest.raises(ValueError, match='source panel'):
        audit_native_execution_panel_clocks(empty_events(), prices(pd.DatetimeIndex([], tz='UTC')))


def test_valid_single_eod_source_bar_and_empty_report():
    index = pd.DatetimeIndex(['2026-11-16 21:00Z'])
    assert audit_native_execution_panel_clocks(empty_events(), prices(index)) == {}


def test_nonempty_valid_event_still_matched():
    index = pd.DatetimeIndex(['2026-11-16 21:00Z', '2026-11-17 21:00Z'])
    timestamp = index[1]
    event = pd.DataFrame([{'instrument_id': 'SPY.SIM', 'ts_event': timestamp,
                           'ts_init': timestamp, 'event_id': 'E1'}])
    result = audit_native_execution_panel_clocks(event, prices(index))
    assert result['SPY']['status'] == 'MODEL_ONLY_SOURCE_CLOCK_MATCH'
    assert result['SPY']['broker_execution_allowed'] is False


def test_zero_fills_still_require_valid_numeric_source_values():
    index = pd.DatetimeIndex(['2026-11-16 21:00Z', '2026-11-17 21:00Z'])
    close = prices(index)
    close.iloc[1, 0] = np.nan
    with pytest.raises(ValueError, match='source prices incomplete'):
        audit_native_execution_panel_clocks(empty_events(), close)
