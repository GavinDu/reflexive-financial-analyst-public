"""Exact RFA EOD panel audit must validate present rows and source symbols.

Uses the byte-matched COMPLETE production panel function with a labeled
stub only for the downstream standalone event clock dependency.
"""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.native_execution_events import (
    audit_native_execution_panel_clocks as audit,
)

DATES = pd.date_range('2026-11-16T21:00:00Z',periods=3,freq='D')


def close(symbol='SPY', prices=(100.,101.,102.)):
    return pd.DataFrame({symbol:list(prices)},index=DATES)


def row_only(n):
    return pd.DataFrame(index=pd.Index(range(n),name='client_order_id'))


@pytest.mark.parametrize('n',[1,2,5,10])
def test_present_event_rows_without_columns_rejected_instead_of_empty(n):
    events=row_only(n)
    assert events.empty and len(events)==n
    with pytest.raises(ValueError, match='instrument column missing'):
        audit(events,close())


@pytest.mark.parametrize('symbol',[1,True, '', 'S'*101])
def test_invalid_source_symbol_rejected_even_if_no_executions(symbol):
    with pytest.raises(ValueError, match='invalid native execution source symbol'):
        audit(pd.DataFrame(),close(symbol))


def test_source_symbol_subclass_is_not_native_typed_identifier():
    class SpoofSymbol(str):
        pass
    with pytest.raises(ValueError,match='invalid native execution source symbol'):
        audit(pd.DataFrame(),close(SpoofSymbol('SPY')))


def test_zero_row_report_remains_research_valid():
    assert audit(pd.DataFrame(),close()) == {}
    typed=pd.DataFrame(columns=['instrument_id','ts_event','ts_init','event_id'])
    assert audit(typed,close()) == {}


def test_zero_row_and_multiasset_native_source_universe_valid():
    c=pd.DataFrame({'SPY':[100.,101.,102.],'QQQ':[200.,201.,202.]},index=DATES)
    assert audit(pd.DataFrame(),c)=={}


def test_positive_valid_native_event_still_uses_standalone_clock_audit():
    frame=pd.DataFrame([{'instrument_id':'SPY.SIM','event_id':'E1',
                         'ts_event':DATES[1],'ts_init':DATES[1]}])
    result=audit(frame,close())
    assert result['SPY']['status']=='MODEL_ONLY_SOURCE_CLOCK_MATCH'
    assert result['SPY']['broker_execution_allowed'] is False


def test_missing_instrument_on_nonzero_report_still_prioritizes_schema_error():
    frame=pd.DataFrame([{'event_id':'E1'}])
    with pytest.raises(ValueError, match='instrument column missing'):
        audit(frame,close(symbol=1))


def test_actual_present_report_with_unknown_symbol_fails_closed():
    frame=pd.DataFrame([{'instrument_id':'QQQ.SIM','event_id':'E1'}])
    with pytest.raises(ValueError,match='unknown source instrument'):
        audit(frame,close())


def test_earlier_nan_source_policy_still_precedes_event_mapping():
    with pytest.raises(ValueError,match='source prices incomplete'):
        audit(pd.DataFrame(),close(prices=(100.,np.nan,102.)))


def test_earlier_float64_source_price_fidelity_still_precedes_empty_report():
    with pytest.raises(ValueError,match='lossless float64'):
        audit(pd.DataFrame(),close(prices=(2**53+1,)*3))


def test_source_utc_day_clock_still_requires_unique_session():
    c=close()
    c.index=pd.DatetimeIndex([DATES[0],DATES[0]+pd.Timedelta(hours=1),DATES[2]])
    with pytest.raises(ValueError,match='source EOD'):
        audit(pd.DataFrame(),c)


def test_inputs_not_mutated():
    c=close();events=pd.DataFrame([{'instrument_id':'SPY.SIM','ts_event':DATES[1],'ts_init':DATES[1],'event_id':'E1'}]);old_c=c.copy(deep=True);old_e=events.copy(deep=True)
    audit(events,c)
    pd.testing.assert_frame_equal(c,old_c)
    pd.testing.assert_frame_equal(events,old_e)
