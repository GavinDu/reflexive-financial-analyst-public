"""Source-local genuine EventRecord -> additive CAR -> typed H5 matrix integration.

No historical publisher receipt, exchange session attestation, or broker access.
"""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.events import EventRecord, make_events
from reflexive.research.hidden.typed_car_matrix import build_source_mature_car_h5


def sources(*, with_future_duplicate=False, duplicate_in_h5=False):
    stamps = pd.bdate_range('2026-11-02', periods=8, tz='UTC') + pd.Timedelta(hours=21)
    if with_future_duplicate:
        stamps = stamps.append(pd.DatetimeIndex([stamps[-1] + pd.Timedelta(hours=1)]))
    if duplicate_in_h5:
        marks = stamps.to_list(); marks[2] = marks[1] + pd.Timedelta(hours=1)
        stamps = pd.DatetimeIndex(marks)
    neutral = pd.DataFrame({'SPY': [.1, -.1] + [0.] * (len(stamps)-2),
                            'GLD': [.02] * len(stamps)}, index=stamps)
    factors = pd.DataFrame({'LF1': [.2] * len(stamps)}, index=stamps)
    raw = [{'date': stamps[0], 'source': 'price_detector', 'confidence': .8}]
    return neutral, factors, raw


def integrated(neutral, factors, raw):
    events = make_events(raw, neutral, factors, attach_arithmetic_car=True)
    result = build_source_mature_car_h5(events, ['SPY', 'GLD'], neutral.index,
                                        decision_asof=neutral.index[4])
    return events, result


def test_nonempty_real_event_record_to_typed_matrix_no_future_information():
    n, f, raw = sources()
    events, a = integrated(n, f, raw)
    assert len(events) == 1
    assert isinstance(events[0], EventRecord)
    assert events[0].response_5d.isna().all()
    newer, newer_factors, newer_raw = sources(with_future_duplicate=True)
    newer_events, b = integrated(newer, newer_factors, newer_raw)
    assert newer_events[0].typed_car_5d.last_observed_session == events[0].typed_car_5d.last_observed_session
    pd.testing.assert_frame_equal(a.data, b.data)
    assert b.data.loc[events[0].event_id, 'SPY'] == pytest.approx(0.0)
    assert b.data.loc[events[0].event_id, 'GLD'] == pytest.approx(.10)
    assert b.broker_execution_allowed is False


def test_real_negative_below_minus_one_residual_remains_research_only():
    n, f, raw = sources(with_future_duplicate=True)
    n.iloc[0,0] = -1.15
    n.iloc[1,0] = .1
    events, result = integrated(n, f, raw)
    assert result.data.iloc[0,0] == pytest.approx(-1.05)
    assert events[0].typed_car_5d.abnormal_return_sum['SPY'] == pytest.approx(-1.05)
    assert events[0].response_5d.isna().all()


def test_real_producer_denies_repeated_utc_days_inside_event_window():
    n, f, raw = sources(duplicate_in_h5=True)
    with pytest.raises(ValueError, match='one observed source session per UTC day'):
        make_events(raw, n, f, attach_arithmetic_car=True)


def test_incomplete_event_is_not_eligible_to_reach_typed_h5_matrix():
    n, f, raw = sources()
    raw[0]['date'] = n.index[5]
    ev, = make_events(raw, n, f, attach_arithmetic_car=True)
    assert ev.typed_car_5d.last_observed_session is None
    with pytest.raises(ValueError, match='mature'):
        build_source_mature_car_h5([ev], ['SPY', 'GLD'], n.index,
                                   decision_asof=n.index[6])


def test_legacy_numerical_event_still_cannot_claim_typed_car_family():
    n, f, raw = sources()
    ev, = make_events(raw, n, f)
    assert ev.typed_car_5d is None
    with pytest.raises(ValueError, match='family'):
        build_source_mature_car_h5([ev], ['SPY', 'GLD'], n.index,
                                   decision_asof=n.index[4])
