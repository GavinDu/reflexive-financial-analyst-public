"""Direct native EOD panel audit: source-clock input integrity only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research import native_execution_events as m


def example():
    t = pd.Timestamp('2026-03-02T21:00:00Z')
    event = pd.DataFrame([{'event_id':'E1','instrument_id':'SPY.SIM','ts_event':t,'ts_init':t}])
    close = pd.DataFrame({'SPY':[10.0]},index=pd.DatetimeIndex([t]))
    return event,close


def test_direct_control_source_clock_and_no_broker():
    events,close=example()
    x=m.audit_native_execution_panel_clocks(events,close)['SPY']
    assert x['status']=='MODEL_ONLY_SOURCE_CLOCK_MATCH'
    assert x['broker_execution_allowed'] is False
    assert x['original_vendor_data_attested'] is False


class ForgedPriceFrame(pd.DataFrame):
    @property
    def _constructor(self):
        return ForgedPriceFrame
    def to_numpy(self, *a, **kw):
        return np.array([[10.0]])  # source is NaN: fake a valid price


def test_forged_close_to_numpy_cannot_make_nan_price_an_observation():
    events,close=example()
    close.iloc[0,0]=np.nan
    spoof=ForgedPriceFrame(close)
    with pytest.raises(TypeError,match='plain DataFrame'):
        m.audit_native_execution_panel_clocks(events,spoof)


class ForgedEventFrame(pd.DataFrame):
    @property
    def _constructor(self):
        return ForgedEventFrame
    def copy(self,deep=True):
        raise AssertionError('untrusted subclass copy not allowed')


def test_forged_events_rejected_before_copy():
    events,close=example()
    with pytest.raises(TypeError,match='plain DataFrame'):
        m.audit_native_execution_panel_clocks(ForgedEventFrame(events),close)


def test_ordinary_caller_event_change_during_price_validation_not_retroactive():
    events,close=example()
    original=close.to_numpy
    t=events.loc[0,'ts_event']
    def modify_event(*a,**k):
        events.loc[0,'ts_event']=t+pd.Timedelta(minutes=15)
        events.loc[0,'ts_init']=t+pd.Timedelta(minutes=15)
        return original(*a,**k)
    close.to_numpy=modify_event
    x=m.audit_native_execution_panel_clocks(events,close)['SPY']
    assert x['status']=='MODEL_ONLY_SOURCE_CLOCK_MATCH'


def test_bounded_source_price_panel_before_copy():
    events,close=example()
    too_wide=pd.DataFrame({f'SYM{k}':[10.0] for k in range(129)},index=close.index)
    with pytest.raises(ValueError,match='reviewed bounds'):
        m.audit_native_execution_panel_clocks(events,too_wide)


def test_bounded_source_events_before_copy():
    _,close=example()
    t=close.index[0]
    too_many=pd.DataFrame({'event_id':['E1']*20001,'instrument_id':['SPY.SIM']*20001,'ts_event':[t]*20001,'ts_init':[t]*20001})
    with pytest.raises(ValueError,match='reviewed bounds'):
        m.audit_native_execution_panel_clocks(too_many,close)


def test_bad_original_close_without_spoof_still_rejected():
    events,close=example()
    close.iloc[0,0]=np.nan
    with pytest.raises(ValueError,match='incomplete'):
        m.audit_native_execution_panel_clocks(events,close)


def test_unmapped_intraday_clock_remains_inconclusive():
    events,close=example()
    t=close.index[0]+pd.Timedelta(minutes=1)
    events.loc[0,'ts_event']=t
    events.loc[0,'ts_init']=t
    x=m.audit_native_execution_panel_clocks(events,close)['SPY']
    assert x['status']=='INCONCLUSIVE_UNMAPPED_EXECUTION_CLOCK'
    assert x['broker_execution_allowed'] is False
