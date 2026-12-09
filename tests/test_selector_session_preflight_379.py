"""Atomic selector source tests with local non-production EventRecord/matrix shims."""
from __future__ import annotations

import pandas as pd
import pytest

from reflexive.research.hidden.typed_walkforward_events import (
    select_asof_typed_car_events,
)


def frame(times):
    idx = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    residual = pd.DataFrame({'GLD': [0.05]*len(idx), 'SPY': [0.02]*len(idx)}, index=idx)
    factors = pd.DataFrame({'LF1': [0.1]*len(idx)}, index=idx)
    return residual, factors


def choose(neutral, factors, raw, *, decision=None):
    if decision is None:
        decision = neutral.index[-1]
    return select_asof_typed_car_events(raw, neutral, factors, ['GLD', 'SPY'], decision_asof=decision)


def test_repeated_utc_day_must_fail_even_if_all_events_are_immature():
    src, fac = frame(['2026-11-02T17:00Z', '2026-11-02T21:00Z',
                      '2026-11-03T21:00Z', '2026-11-04T21:00Z',
                      '2026-11-05T21:00Z'])
    with pytest.raises(ValueError, match='one observed source session per UTC day'):
        choose(src, fac, [{'date':src.index[2], 'confidence': 0.7}])


def test_repeated_utc_day_must_fail_even_if_no_events_supplied():
    src, fac = frame(['2026-11-02T17:00Z', '2026-11-02T21:00Z',
                      '2026-11-03T21:00Z', '2026-11-04T21:00Z'])
    with pytest.raises(ValueError, match='one observed source session per UTC day'):
        choose(src, fac, [])


def test_repeated_utc_day_after_decision_not_allowed_to_rewrite_earlier_decision():
    src, fac = frame(['2026-11-02T21:00Z', '2026-11-03T21:00Z',
                      '2026-11-04T21:00Z', '2026-11-05T21:00Z',
                      '2026-11-06T21:00Z', '2026-11-09T20:00Z',
                      '2026-11-09T21:00Z'])
    decision = src.index[4]
    result = choose(src, fac, [{'date': src.index[1], 'confidence': 0.7}], decision=decision)
    # Source from Nov 9, including its duplicate intra-day bar, must not
    # influence an earlier Nov 6 decision's source contract.
    assert result == []


def test_valid_four_observed_days_stay_inconclusive_without_imputation():
    src, fac = frame(['2026-11-02T21:00Z', '2026-11-03T21:00Z',
                      '2026-11-04T21:00Z', '2026-11-05T21:00Z'])
    before = src.copy(deep=True)
    assert choose(src, fac, [{'date': src.index[0], 'confidence': 0.7}]) == []
    pd.testing.assert_frame_equal(before, src)


def test_valid_fifth_observed_day_is_mature_and_keeps_response_origin():
    src, fac = frame(['2026-11-02T21:00Z', '2026-11-03T21:00Z',
                      '2026-11-04T21:00Z', '2026-11-05T21:00Z',
                      '2026-11-06T21:00Z'])
    result = choose(src, fac, [{'date': src.index[0], 'confidence':0.7}])
    assert len(result) == 1 and result[0].date == src.index[0]


def test_timezone_dst_closes_preserve_unique_utc_source_days():
    idx = pd.DatetimeIndex([
        pd.Timestamp('2026-10-29 16:00',tz='America/New_York'),
        pd.Timestamp('2026-10-30 16:00',tz='America/New_York'),
        pd.Timestamp('2026-11-02 16:00',tz='America/New_York'),
        pd.Timestamp('2026-11-03 16:00',tz='America/New_York'),
        pd.Timestamp('2026-11-04 16:00',tz='America/New_York'),
    ])
    src, fac=frame([d.isoformat() for d in idx.tz_convert('UTC')])
    src.index=idx
    fac.index=idx
    assert len(choose(src,fac,[{'date':idx[0],'confidence':1.0}])) == 1


def test_naive_source_not_upgraded_to_aware_clock():
    src, fac=frame(['2026-11-02T21:00Z', '2026-11-03T21:00Z',
                    '2026-11-04T21:00Z', '2026-11-05T21:00Z'])
    src.index=src.index.tz_localize(None)
    fac.index=fac.index.tz_localize(None)
    with pytest.raises(ValueError,match='aware'):
        choose(src,fac,[])


def test_future_duplicate_does_not_retroactively_change_mature_car_cohort():
    src, fac = frame(['2026-11-02T21:00Z', '2026-11-03T21:00Z',
                      '2026-11-04T21:00Z', '2026-11-05T21:00Z',
                      '2026-11-06T21:00Z', '2026-11-09T20:00Z',
                      '2026-11-09T21:00Z'])
    at = src.index[4]
    asof = choose(src.iloc[:5], fac.iloc[:5],
                  [{'date':src.index[0], 'confidence': 0.7}], decision=at)
    with_future = choose(src, fac,
                  [{'date':src.index[0], 'confidence': 0.7}], decision=at)
    assert len(asof) == len(with_future) == 1
    for left, right in zip(asof, with_future, strict=True):
        for name in ("event_id", "date", "label", "event_type", "confidence",
                     "source", "event_car_family", "typed_car_1d", "typed_car_5d"):
            assert getattr(left, name) == getattr(right, name)
        for name in ("factor_state", "response_1d", "response_5d"):
            pd.testing.assert_series_equal(getattr(left, name), getattr(right, name),
                                           check_exact=True)
    with pytest.raises(ValueError, match="one observed source session per UTC day"):
        choose(src, fac, [{"date": src.index[0], "confidence": 0.7}])
