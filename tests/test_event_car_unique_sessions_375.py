"""Source-observed *session* is not an arbitrary intraday source bar.

These tests target both the exact original CAR producer and typed H5 consumer.
No original first-known venue receipts are assumed or manufactured.
"""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.event_car import cumulative_arithmetic_event_residual
from reflexive.research.hidden.events import EventRecord
from reflexive.research.hidden.typed_car_matrix import build_source_mature_car_h5


def observed(days=None):
    if days is None:
        days = ["2026-11-02T21:00Z", "2026-11-03T21:00Z", "2026-11-04T21:00Z",
                "2026-11-05T21:00Z", "2026-11-06T21:00Z", "2026-11-09T21:00Z"]
    dates = pd.DatetimeIndex(pd.to_datetime(days, utc=True))
    return pd.DataFrame({"GLD": [0.10] * len(dates), "VOO": [-0.05] * len(dates)}, index=dates)


def record(frame):
    d = frame.index[0]
    one = cumulative_arithmetic_event_residual(frame, d, horizon_source_sessions=1)
    five = cumulative_arithmetic_event_residual(frame, d, horizon_source_sessions=5)
    return EventRecord("E1", d, "synthetic", "labeled",
                       response_1d=pd.Series(np.nan, index=frame.columns, dtype=float),
                       response_5d=pd.Series(np.nan, index=frame.columns, dtype=float),
                       typed_car_1d=one, typed_car_5d=five)


def test_original_malformed_five_bar_four_day_cannot_be_h5_car():
    frame = observed(["2026-11-02T16:00Z", "2026-11-02T21:00Z", "2026-11-03T21:00Z",
                      "2026-11-04T21:00Z", "2026-11-05T21:00Z"])
    with pytest.raises(ValueError, match="one.*UTC.*day"):
        cumulative_arithmetic_event_residual(frame, frame.index[0], horizon_source_sessions=5)


def test_typed_matrix_rejects_repeat_utc_day_even_if_car_fields_are_forged_mature():
    good = observed()
    rec = record(good)
    dup = pd.DatetimeIndex(pd.to_datetime([
        "2026-11-02T16:00Z", "2026-11-02T21:00Z", "2026-11-03T21:00Z",
        "2026-11-04T21:00Z", "2026-11-05T21:00Z", "2026-11-06T21:00Z"], utc=True))
    # Counterfeited metadata: syntactically finite complete fields with matching
    # event/last source clocks, but source index contains two 'sessions' on Nov2.
    rec.date = dup[0]
    rec.typed_car_1d = cumulative_arithmetic_event_residual(
        pd.DataFrame({"GLD": [0.1], "VOO": [-0.05]}, index=dup[:1]), dup[0],
        horizon_source_sessions=1)
    from reflexive.research.hidden.event_car import ArithmeticResidualCAR
    rec.typed_car_5d = ArithmeticResidualCAR(
        rec.typed_car_1d.response_schema, dup[0], dup[4], 5,
        pd.Series({"GLD": 0.5, "VOO": -0.25}))
    with pytest.raises(ValueError, match="one.*UTC.*day"):
        build_source_mature_car_h5([rec], ["GLD", "VOO"], dup, decision_asof=dup[5])


def test_one_per_day_valid_h5_and_exact_maturity_boundary():
    frame = observed()
    rec = record(frame)
    assert rec.typed_car_5d.abnormal_return_sum["GLD"] == pytest.approx(0.5)
    assert rec.typed_car_5d.last_observed_session == frame.index[4]
    answer = build_source_mature_car_h5([rec], ["GLD", "VOO"], frame.index,
                                        decision_asof=frame.index[4])
    assert answer.data.loc["E1", "GLD"] == pytest.approx(0.5)
    assert answer.source_first_known_attested is False
    assert answer.broker_execution_allowed is False


def test_local_clock_dst_crossing_does_not_create_duplicate_utc_day():
    # True source-observed NYC closes straddling DST, one per UTC day.
    bars = pd.DatetimeIndex([
        pd.Timestamp("2026-10-29 16:00", tz="America/New_York"),
        pd.Timestamp("2026-10-30 16:00", tz="America/New_York"),
        pd.Timestamp("2026-11-02 16:00", tz="America/New_York"),
        pd.Timestamp("2026-11-03 16:00", tz="America/New_York"),
        pd.Timestamp("2026-11-04 16:00", tz="America/New_York")
    ])
    frame = observed([d.isoformat() for d in bars.tz_convert("UTC")])
    val = cumulative_arithmetic_event_residual(frame, frame.index[0])
    assert val.mature_all_assets is True
    assert val.abnormal_return_sum["VOO"] == pytest.approx(-0.25)


def test_generator_retains_incomplete_h5_unknown_when_only_four_real_days():
    frame = observed().iloc[:4]
    result = cumulative_arithmetic_event_residual(frame, frame.index[0])
    assert result.last_observed_session is None
    assert result.abnormal_return_sum.isna().all()


def test_generator_rejects_two_different_timezones_same_utc_day():
    ix = pd.DatetimeIndex(pd.to_datetime([
        "2026-11-02T20:00Z", "2026-11-02T22:00Z", "2026-11-03T21:00Z",
        "2026-11-04T21:00Z", "2026-11-05T21:00Z"], utc=True))
    frame = observed([d.isoformat() for d in ix])
    frame.index = ix.tz_convert("America/New_York")
    with pytest.raises(ValueError, match="one.*UTC.*day"):
        cumulative_arithmetic_event_residual(frame, frame.index[0])


def test_additive_residual_below_minus_one_remains_valid_research_only():
    frame = observed()
    frame.iloc[0, 0] = -1.15
    frame.iloc[1, 0] = 0.10
    result = cumulative_arithmetic_event_residual(frame, frame.index[0])
    assert result.abnormal_return_sum["GLD"] == pytest.approx(-0.75)
    assert not result.broker_execution_allowed
    assert not result.source_first_known_attested


def test_post_window_value_corruption_does_not_retroactively_change_car():
    frame = observed()
    reference = cumulative_arithmetic_event_residual(frame, frame.index[0])
    frame.iloc[-1, 0] = float("inf")
    altered = cumulative_arithmetic_event_residual(frame, frame.index[0])
    pd.testing.assert_series_equal(reference.abnormal_return_sum,
                                   altered.abnormal_return_sum)
    assert altered.last_observed_session == reference.last_observed_session


def test_one_session_horizon_is_still_exact_event_row():
    frame = observed()
    result = cumulative_arithmetic_event_residual(frame, frame.index[2],
                                                  horizon_source_sessions=1)
    assert result.abnormal_return_sum["GLD"] == pytest.approx(.10)
    assert result.last_observed_session == frame.index[2]


def test_inputs_never_mutated_by_session_shape_validation():
    frame = observed()
    original = frame.copy(deep=True)
    rec = record(frame)
    build_source_mature_car_h5([rec], ["GLD", "VOO"], frame.index,
                               decision_asof=frame.index[-1])
    pd.testing.assert_frame_equal(frame, original)


def test_matrix_future_duplicate_does_not_rewrite_past_but_fails_when_observed():
    frame = observed()
    rec = record(frame)
    bad_idx = frame.index.append(pd.DatetimeIndex([frame.index[-1] + pd.Timedelta(hours=1)]))
    before = build_source_mature_car_h5([rec], ["GLD", "VOO"], frame.index,
                                        decision_asof=frame.index[-1])
    after = build_source_mature_car_h5([rec], ["GLD", "VOO"], bad_idx,
                                       decision_asof=frame.index[-1])
    pd.testing.assert_frame_equal(before.data, after.data, check_exact=True)
    assert before.event_sessions == after.event_sessions
    assert before.last_response_sessions == after.last_response_sessions
    assert before.decision_asof == after.decision_asof
    assert not after.broker_execution_allowed
    with pytest.raises(ValueError, match="one.*UTC.*day"):
        build_source_mature_car_h5([rec], ["GLD", "VOO"], bad_idx,
                                   decision_asof=bad_idx[-1])
