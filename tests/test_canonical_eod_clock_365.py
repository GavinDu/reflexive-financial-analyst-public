"""#365: canonical next-observed EOD close != next arbitrary intraday tick.

A single observed bar per UTC date is necessary for an EOD research model,
not proof of true exchange auction execution, source first-known or broker fill.
"""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from reflexive.research.backtest import backtest, backtest_from_returns


def source(index=None):
    if index is None:
        index = pd.bdate_range('2026-11-13',periods=5,tz='UTC')
    close=pd.DataFrame({'SPY':[100.,200.,400.,800.,800.][:len(index)]},index=index)
    target=pd.DataFrame({'SPY':[1.]},index=index[:1])
    return close,target


def test_real_original_utc_same_day_intraday_marks_no_longer_masquerade_as_two_eods():
    source_index=pd.DatetimeIndex([
        '2026-11-16T09:30:00Z','2026-11-16T16:00:00Z',
        '2026-11-17T16:00:00Z','2026-11-18T16:00:00Z'])
    close,target=source(source_index)
    assert source_index.is_unique and source_index.is_monotonic_increasing
    assert not source_index.tz_convert('UTC').normalize().is_unique
    before=(close.copy(deep=True),target.copy(deep=True))
    with pytest.raises(ValueError,match='one observed bar per UTC session'):
        backtest(close,target,cost_bps=0.)
    pd.testing.assert_frame_equal(close,before[0])
    pd.testing.assert_frame_equal(target,before[1])


def test_cross_timezone_local_different_dates_still_same_utc_source_day():
    # First local timestamp is Sunday evening, next is Monday afternoon;
    # BOTH belong to UTC Monday and cannot form two modeled EOD sessions.
    index=pd.DatetimeIndex([
        '2026-11-15T23:30:00-05:00','2026-11-16T16:00:00-05:00',
        '2026-11-17T16:00:00-05:00'])
    close,target=source(index)
    assert index[0].date() != index[1].date()
    assert index[0].tz_convert('UTC').date()==index[1].tz_convert('UTC').date()
    with pytest.raises(ValueError,match='one observed bar per UTC session'):
        backtest(close,target)


def test_distinct_actual_observed_utc_days_keep_next_close_execution_clock():
    ix=pd.bdate_range('2026-11-13',periods=5,tz='UTC')
    close,target=source(ix)
    got=backtest(close,target,cost_bps=0.)
    assert got['returns'].iloc[0]==pytest.approx(0.)
    assert got['returns'].iloc[1]==pytest.approx(0.)
    assert got['returns'].iloc[2]==pytest.approx(1.)
    assert got['held_weights'].iloc[0,0]==0
    assert got['held_weights'].iloc[1,0]==pytest.approx(1.)
    assert got['stats']['n_days']==5


def test_friday_to_monday_is_one_source_transition_not_calendar_day_count():
    ix=pd.bdate_range('2026-11-13',periods=5,tz='UTC')
    assert (ix[1]-ix[0]).days==3
    close,target=source(ix)
    out=backtest(close,target,cost_bps=0.)
    assert out['returns'].iloc[1]==pytest.approx(0)
    assert out['returns'].iloc[2]==pytest.approx(1)


def test_arbitrary_utc_time_on_distinct_days_is_still_a_model_bar_not_venue_proof():
    ix=pd.DatetimeIndex([
        '2026-11-16T09:30:00Z','2026-11-17T16:00:00Z',
        '2026-11-18T23:00:00Z'])
    close,target=source(ix)
    result=backtest(close,target,cost_bps=0)
    assert len(result['returns'])==3
    assert 'idealized' in result['execution_assumptions']


def test_naive_datetime_index_keeps_backward_compatible_synthetic_research():
    ix=pd.bdate_range('2026-11-13',periods=5)
    close,target=source(ix)
    out=backtest(close,target,cost_bps=0)
    assert len(out['returns'])==5
    assert out['returns'].iloc[1]==pytest.approx(0)


@pytest.mark.parametrize('index', [
    pd.RangeIndex(5),
    pd.period_range('2026-11-13',periods=5,freq='D'),
    pd.Index(['2026-11-13','2026-11-16','2026-11-17','2026-11-18','2026-11-19']),
])
def test_non_datetime_source_cannot_imply_eod_session(index):
    close,target=source(index)
    with pytest.raises(ValueError,match='datetime source sessions'):
        backtest(close,target)


def test_non_datetime_signal_clock_refused_even_if_index_labels_match():
    close,target=source()
    # Pandas normally produces a DatetimeIndex from timestamps; an explicit
    # generic object Index is not a certified source EOD clock.
    target.index=pd.Index(list(target.index),dtype=object)
    assert not isinstance(target.index,pd.DatetimeIndex)
    with pytest.raises(ValueError,match='datetime signal sessions'):
        backtest(close,target)


def test_duplicate_exact_or_reversed_source_does_not_bypass_source_preflight():
    close,target=source()
    for altered in (close.set_axis(close.index.insert(1,close.index[0])[:-1],axis=0),
                    close.iloc[::-1]):
        with pytest.raises(ValueError,match='sorted unique'):
            backtest(altered,target)


def test_same_utc_day_close_after_near_midnight_requires_same_bar_rejection():
    ix=pd.DatetimeIndex([
        '2026-11-16T00:00:00Z','2026-11-16T23:59:59Z',
        '2026-11-17T16:00:00Z'])
    close,target=source(ix)
    with pytest.raises(ValueError,match='one observed bar per UTC session'):
        backtest(close,target)


def test_lower_level_explicit_interval_engine_not_silently_changed_to_daily():
    ix=pd.DatetimeIndex([
        '2026-11-16T09:30:00Z','2026-11-16T16:00:00Z',
        '2026-11-17T16:00:00Z'])
    returns=pd.DataFrame({'SPY':[0.,1.,1.]},index=ix)
    positions=pd.DataFrame({'SPY':[0.,1.,1.]},index=ix)
    result=backtest_from_returns(returns,positions,rebalance_at='interval_end',cost_bps=0)
    assert len(result['returns'])==3
    assert result['returns'].iloc[1]==pytest.approx(0)
    assert result['returns'].iloc[2]==pytest.approx(1)
    assert 'interval_end' in result['execution_assumptions']


def test_price_missing_and_boolean_position_data_remain_invalid():
    close,target=source()
    close.iloc[1,0]=np.nan
    with pytest.raises(ValueError,match='finite and positive'):
        backtest(close,target)
    close,target=source()
    target['SPY']=[True]
    with pytest.raises(ValueError,match='typed numeric'):
        backtest(close,target)


def test_no_unobserved_signal_row_or_unknown_symbol_injected_as_order():
    close,target=source()
    impossible=target.copy();impossible.index=impossible.index+pd.Timedelta(hours=1)
    with pytest.raises(ValueError,match='align exactly'):
        backtest(close,impossible)
    with pytest.raises(ValueError,match='unknown assets'):
        backtest(close,target.rename(columns={'SPY':'BOGUS'}))


def test_valid_source_unchanged_after_cash_and_fee_accounting():
    close,target=source()
    c0,t0=deepcopy(close),deepcopy(target)
    priced=backtest(close,target,cost_bps=5)
    free=backtest(close,target,cost_bps=0)
    assert priced['equity'].iloc[-1]<free['equity'].iloc[-1]
    assert priced['fees'].sum()>0
    assert np.isfinite(priced['equity']).all()
    pd.testing.assert_frame_equal(close,c0)
    pd.testing.assert_frame_equal(target,t0)
