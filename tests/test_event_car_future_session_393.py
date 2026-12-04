"""A complete historical H1/H5 response cannot depend on later source EOD duplicates."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.event_car import cumulative_arithmetic_event_residual


def residuals(*, future_repeat=False, past_repeat=False, intrawindow=False):
    idx = pd.bdate_range('2026-11-02', periods=8, tz='UTC') + pd.Timedelta(hours=21)
    if future_repeat:
        idx = idx.append(pd.DatetimeIndex([idx[-1] + pd.Timedelta(hours=1)]))
    if past_repeat:
        stamps = idx.to_list(); stamps[1] = stamps[0] + pd.Timedelta(hours=1)
        idx = pd.DatetimeIndex(stamps)
    if intrawindow:
        stamps = idx.to_list(); stamps[3] = stamps[2] + pd.Timedelta(hours=1)
        idx = pd.DatetimeIndex(stamps)
    return pd.DataFrame({'SPY': np.zeros(len(idx)), 'GLD': np.ones(len(idx))*.01}, index=idx)


def calculate(frame, *, horizon=5, event=0):
    return cumulative_arithmetic_event_residual(frame, frame.index[event],
                                                 horizon_source_sessions=horizon)


@pytest.mark.parametrize('horizon', [1, 5])
def test_mature_car_is_invariant_to_future_same_utc_day_bar(horizon):
    past = residuals()
    new = residuals(future_repeat=True)
    earlier = calculate(past, horizon=horizon)
    replay = calculate(new, horizon=horizon)
    pd.testing.assert_series_equal(earlier.abnormal_return_sum, replay.abnormal_return_sum)
    assert earlier.last_observed_session == replay.last_observed_session
    assert replay.mature_all_assets
    assert not replay.broker_execution_allowed
    assert not replay.source_first_known_attested


def test_duplicate_source_day_inside_h5_maturity_window_rejected():
    frame = residuals(intrawindow=True)
    with pytest.raises(ValueError, match='one observed source session per UTC day'):
        calculate(frame)


def test_duplicate_source_day_before_event_is_not_ignored():
    frame = residuals(past_repeat=True)
    with pytest.raises(ValueError, match='one observed source session per UTC day'):
        calculate(frame, event=2)


def test_four_real_session_rows_stay_unknown_not_implicitly_zero():
    frame = residuals().iloc[:4]
    result = calculate(frame)
    assert result.last_observed_session is None
    assert result.abnormal_return_sum.isna().all()
    assert not result.mature_all_assets


def test_genuine_negative_abnormal_residual_remains_additive():
    frame = residuals()
    frame.iloc[0,0] = -1.15
    frame.iloc[1,0] = .10
    result = calculate(frame)
    assert result.abnormal_return_sum['SPY'] == pytest.approx(-1.05)
    assert result.response_schema.endswith('arithmetic-residual-car/v1')


def test_future_object_dtype_change_does_not_mutate_historical_car():
    frame = residuals()
    original = calculate(frame)
    later = frame.astype(object)
    later.iloc[-1,0] = 'UNOBSERVED REVISION'
    changed = calculate(later)
    pd.testing.assert_series_equal(changed.abnormal_return_sum, original.abnormal_return_sum)


def test_source_not_mutated_even_on_complete_h5():
    frame = residuals()
    copy = frame.copy(deep=True)
    calculate(frame)
    pd.testing.assert_frame_equal(copy, frame)


def test_duplicate_instant_after_h5_is_still_invalid_source_shape():
    frame = residuals()
    idx = frame.index.to_list(); idx[-1] = idx[-2]
    frame.index = pd.DatetimeIndex(idx)
    with pytest.raises(ValueError, match='ordered aware typed numeric source residuals'):
        calculate(frame)


def test_nonfinite_within_h5_remains_rejected():
    frame = residuals()
    frame.iloc[2,0] = float('inf')
    with pytest.raises(ValueError, match='cannot be infinite'):
        calculate(frame)
