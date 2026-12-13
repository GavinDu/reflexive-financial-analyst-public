"""Future source rows cannot retroactively rewrite a mature CAR event matrix."""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.event_car import _CAR_SCHEMA, ArithmeticResidualCAR
from reflexive.research.hidden.events import EventRecord
from reflexive.research.hidden.typed_car_matrix import build_source_mature_car_h5

ASSETS = ['SPY', 'GLD']


def source(future_repeat=False, past_repeat=False):
    idx = pd.bdate_range('2026-11-02', periods=7, tz='UTC') + pd.Timedelta(hours=21)
    if future_repeat:
        idx = idx.append(pd.DatetimeIndex([idx[-1] + pd.Timedelta(hours=1)]))
    if past_repeat:
        marks = idx.to_list()
        marks[1] = marks[0] + pd.Timedelta(hours=1)
        idx = pd.DatetimeIndex(marks)
    return idx


def observed_event(idx):
    before = pd.Series([np.nan, np.nan], index=ASSETS, dtype=float)
    h1 = ArithmeticResidualCAR(_CAR_SCHEMA, idx[0], idx[0], 1,
                               pd.Series([-1.15, .1], index=ASSETS))
    h5 = ArithmeticResidualCAR(_CAR_SCHEMA, idx[0], idx[4], 5,
                               pd.Series([-.75, .25], index=ASSETS))
    return EventRecord(event_id='EV-01', date=idx[0], label='Test source event',
                       event_type='price_shock', response_1d=before.copy(),
                       response_5d=before.copy(), typed_car_1d=h1, typed_car_5d=h5)


def build(idx, decision):
    return build_source_mature_car_h5([observed_event(idx)], ASSETS, idx,
                                      decision_asof=decision)


def test_future_same_day_bar_cannot_retroactively_reject_past_h5():
    good = source()
    extended = source(future_repeat=True)
    before = build(good, good[4])
    after = build(extended, extended[4])
    pd.testing.assert_frame_equal(before.data, after.data)
    assert after.last_response_sessions == before.last_response_sessions
    assert after.broker_execution_allowed is False
    assert after.source_first_known_attested is False


def test_future_timezone_mapped_bar_cannot_change_past_decision():
    old = source().tz_convert('America/New_York')
    expanded = source(future_repeat=True).tz_convert('America/New_York')
    a = build(old, old[5]); b = build(expanded, expanded[5])
    pd.testing.assert_frame_equal(a.data, b.data)


def test_duplicate_utc_day_on_or_before_decision_fails():
    idx = source(past_repeat=True)
    with pytest.raises(ValueError, match='one observed source session per UTC day'):
        build(idx, idx[5])


def test_h5_immature_even_if_future_source_row_exists():
    idx = source()
    with pytest.raises(ValueError, match='not mature by decision cutoff'):
        build(idx, idx[3])


def test_event_positive_and_negative_additive_car_preserves_family():
    idx = source()
    result = build(idx, idx[4])
    assert result.data.iloc[0, 0] == pytest.approx(-.75)
    assert result.response_origin == 'event_inclusive'
    assert result.horizon_source_sessions == 5
    assert result.data.index.tolist() == ['EV-01']


def test_input_sessions_never_mutated():
    idx = source()
    copy = idx.copy()
    build(idx, idx[4])
    pd.testing.assert_index_equal(idx, copy)


def test_duplicate_exact_timestamp_is_always_rejected():
    idx = source()
    duplicate = idx.to_list()
    duplicate[1] = duplicate[0]
    with pytest.raises(ValueError, match='ordered aware observed source sessions'):
        build(pd.DatetimeIndex(duplicate), idx[5])


def test_wrong_asset_order_cannot_impersonate_car():
    idx = source()
    event = observed_event(idx)
    swapped = ASSETS[::-1]
    event.typed_car_1d = ArithmeticResidualCAR(
        _CAR_SCHEMA, idx[0], idx[0], 1, pd.Series([.1, -1.15], index=swapped))
    event.typed_car_5d = ArithmeticResidualCAR(
        _CAR_SCHEMA, idx[0], idx[4], 5, pd.Series([.25, -.75], index=swapped))
    with pytest.raises(ValueError, match='asset order'):
        build_source_mature_car_h5([event], ASSETS, idx, decision_asof=idx[4])


def test_nonfinite_car_numerical_values_are_refused():
    idx = source()
    event = observed_event(idx)
    event.typed_car_5d = ArithmeticResidualCAR(
        _CAR_SCHEMA, idx[0], idx[4], 5, pd.Series([np.nan, .25], index=ASSETS))
    with pytest.raises(ValueError, match='finite H5'):
        build_source_mature_car_h5([event], ASSETS, idx, decision_asof=idx[4])


def test_duplicate_event_identity_does_not_overwrite_row():
    idx = source()
    a = observed_event(idx)
    with pytest.raises(ValueError, match='duplicate typed CAR event identity'):
        build_source_mature_car_h5([a, observed_event(idx)], ASSETS, idx,
                                    decision_asof=idx[4])


def test_mature_output_is_defensive_copy():
    idx = source()
    result = build(idx, idx[4])
    prior = result.data.copy(deep=True)
    altered = result.data
    altered.iloc[0, 0] = 9000.0
    pd.testing.assert_frame_equal(prior, result.data)
    assert result.broker_execution_allowed is False
