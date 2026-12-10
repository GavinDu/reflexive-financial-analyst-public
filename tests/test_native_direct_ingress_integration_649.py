"""Previously closed 563 direct entry protections integrated with newer #647 EOD panel."""
import pandas as pd
import pytest

from reflexive.research.native_execution_events import (
    audit_native_execution_eod_clocks as audit,
)


def example():
    t=pd.Timestamp('2026-01-05T21:00Z')
    events=pd.DataFrame([{'event_id':'E1','instrument_id':'SPY.SIM','ts_event':t,'ts_init':t}])
    return events,pd.DatetimeIndex([t])
def call(events,dates):
    return audit(events,dates,instrument_id='SPY.SIM')

def test_valid_original_event_no_trade_authority():
    ev,dates=example();x=call(ev,dates)
    assert x['status']=='MODEL_ONLY_SOURCE_CLOCK_MATCH'
    assert x['broker_execution_allowed'] is False

class ForgedEvents(pd.DataFrame):
    @property
    def _constructor(self): return ForgedEvents
    def to_dict(self,*args,**kwargs):
        raise AssertionError('overridden to_dict should not run')

class ForgedDates(pd.DatetimeIndex):
    pass

@pytest.mark.parametrize('which',['event','calendar'])
def test_reject_subclasses_before_calling_overrides(which):
    ev,dates=example()
    if which=='event':ev=ForgedEvents(ev)
    else:dates=ForgedDates(dates)
    with pytest.raises(TypeError, match='plain'):
        call(ev,dates)

def test_native_event_caller_mutation_after_capture_does_not_forge_report_count():
    ev,dates=example();original=ev.to_dict
    def mutate(*args,**kwargs):
        capture=original(*args,**kwargs)
        ev.loc[len(ev)]=capture[0]
        return capture
    ev.to_dict=mutate
    x=call(ev,dates)
    assert x['modeled_executions_checked']==1

@pytest.mark.parametrize('size',[20001,20002])
def test_calendar_cap(size):
    ev,_=example()
    dates=pd.date_range('1960-01-01T21:00:00Z',periods=size, tz='UTC')
    with pytest.raises(ValueError, match='reviewed bounds'):
        call(ev,dates)

def test_wide_event_cap():
    ev,dates=example();ev=pd.concat([ev,pd.DataFrame({f'x{i}':[0] for i in range(125)})],axis=1)
    with pytest.raises(ValueError, match='reviewed bounds'):
        call(ev,dates)

def test_same_day_event_is_not_sufficient_to_match_intraday_time():
    ev,dates=example();ev.loc[0,'ts_event']+=pd.Timedelta(minutes=1);ev.loc[0,'ts_init']+=pd.Timedelta(minutes=1)
    assert call(ev,dates)['status']=='INCONCLUSIVE_UNMAPPED_EXECUTION_CLOCK'

def test_invalid_processing_order_rejected():
    ev,dates=example();ev.loc[0,'ts_init']-=pd.Timedelta(seconds=1)
    with pytest.raises(ValueError,match='processing before event'):
        call(ev,dates)

def test_zero_events_still_model_only():
    ev,dates=example();x=call(ev.iloc[:0],dates)
    assert x['modeled_executions_checked']==0
    assert x['broker_execution_allowed'] is False
