"""Adversarial combined #561 source-copy and #643/#645 EOD clock/price controls."""
import numpy as np
import pandas as pd
import pytest
from reflexive.research.native_execution_events import audit_native_execution_panel_clocks

T = pd.date_range('2026-11-16 21:00Z', periods=3, freq='D')
def close(v):
    return pd.DataFrame({'SPY': v}, index=T)
def event(ts=None):
    t=T[1] if ts is None else ts
    return pd.DataFrame([{'ts_event':t,'ts_init':t,'instrument_id':'SPY.SIM','event_id':'E1'}])

@pytest.mark.parametrize('v',[2**53+1, 2**53+3, 2**63-1, 2**64-1])
def test_lossy_source_integer_rejected_after_private_snapshot(v):
    with pytest.raises(ValueError,match='lossless'):
        audit_native_execution_panel_clocks(event(),close([v]*3))

@pytest.mark.parametrize('v',[2**53, 2**54, 100])
def test_valid_exact_integer_remains_valid(v):
    x=audit_native_execution_panel_clocks(event(),close([v]*3))
    assert x['SPY']['status']=='MODEL_ONLY_SOURCE_CLOCK_MATCH'
    assert x['SPY']['broker_execution_allowed'] is False

@pytest.mark.parametrize('t',[pd.DatetimeIndex(['2026-11-16','2026-11-17']),
                            pd.DatetimeIndex(['2026-11-16 21:00Z','2026-11-16 22:00Z']),
                            pd.DatetimeIndex(['2026-11-18 21:00Z','2026-11-17 21:00Z'])])
def test_empty_events_do_not_bypass_source_sessions(t):
    c=pd.DataFrame({'SPY':[100.]*len(t)},index=t)
    with pytest.raises(ValueError, match='source EOD'):
        audit_native_execution_panel_clocks(pd.DataFrame(),c)

def test_empty_events_good_source():
    assert audit_native_execution_panel_clocks(pd.DataFrame(),close([100.]*3))=={}

def test_intraday_clock_inconclusive():
    x=audit_native_execution_panel_clocks(event(T[1]+pd.Timedelta(minutes=1)),close([100.]*3))
    assert x['SPY']['status']=='INCONCLUSIVE_UNMAPPED_EXECUTION_CLOCK'
    assert x['SPY']['broker_execution_allowed'] is False

def test_nonmutation_of_original_receipts():
    c=close([100.]*3);e=event();beforec=c.copy(deep=True);beforee=e.copy(deep=True)
    audit_native_execution_panel_clocks(e,c)
    pd.testing.assert_frame_equal(c,beforec)
    pd.testing.assert_frame_equal(e,beforee)

def test_oversized_mark_source_cap_holds_with_empty_events():
    c=pd.DataFrame({f'S{k}':[100.] for k in range(129)},index=T[:1])
    with pytest.raises(ValueError,match='reviewed bounds'):
        audit_native_execution_panel_clocks(pd.DataFrame(),c)
