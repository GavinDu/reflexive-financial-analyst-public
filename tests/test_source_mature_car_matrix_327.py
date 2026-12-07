"""#327: a typed, source-mature CAR matrix is never a price-return KDE."""
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.event_car import ArithmeticResidualCAR
from reflexive.research.hidden.events import make_events
from reflexive.research.hidden.typed_car_matrix import build_source_mature_car_h5


def sample(n=10):
    idx = pd.bdate_range("2026-01-05", periods=n, tz="UTC")
    r = pd.DataFrame({"SPY": [0.1, -0.1] + [0.] * (n - 2),
                      "QQQ": [0.03] * n}, index=idx)
    factors = pd.DataFrame({"LF1": [0.15] * n}, index=idx)
    raw = [{"date": idx[0], "confidence": 0.6, "source": "price_detector"},
           {"date": idx[1], "confidence": 0.7, "source": "price_detector"}]
    return idx, r, factors, raw


def typed(n=10):
    idx, r, factors, raw = sample(n)
    return idx, r, make_events(raw, r, factors, attach_arithmetic_car=True)


def build(events=None, idx=None, *, decision=None, assets=None):
    default_idx, _, default_events = typed()
    return build_source_mature_car_h5(
        default_events if events is None else events,
        ["SPY", "QQQ"] if assets is None else assets,
        default_idx if idx is None else idx,
        decision_asof=default_idx[5] if decision is None else decision,
    )


def test_mature_inclusive_h5_preserves_additive_units_and_source_ends():
    idx, _r, evs = typed()
    result = build(evs, idx, decision=idx[5])
    assert result.response_schema == "rfa/event-response/arithmetic-residual-car/v1"
    assert result.response_origin == "event_inclusive"
    assert result.horizon_source_sessions == 5
    assert result.decision_asof == idx[5]
    assert result.event_sessions == (idx[0], idx[1])
    assert result.last_response_sessions == (idx[4], idx[5])
    assert list(result.data.columns) == ["SPY", "QQQ"]
    assert result.data.loc[evs[0].event_id, "SPY"] == pytest.approx(0)
    assert result.data.loc[evs[0].event_id, "QQQ"] == pytest.approx(0.15)
    assert result.source_first_known_attested is False
    assert result.broker_execution_allowed is False
    assert result.promotion_authorized is False


def test_exact_five_source_rows_inclusive_is_mature_not_partial():
    idx, r, factors, raw = sample(5)
    only = make_events(raw[:1], r, factors, attach_arithmetic_car=True)
    result = build_source_mature_car_h5(
        only, ["SPY", "QQQ"], idx, decision_asof=idx[-1]
    )
    assert result.last_response_sessions == (idx[4],)
    assert result.data.loc[only[0].event_id, "SPY"] == pytest.approx(0.)


def test_valid_less_than_minus_one_regression_residual_is_not_price():
    idx, r, factors, raw = sample()
    r.iloc[0, 0] = -1.15
    evs = make_events(raw, r, factors, attach_arithmetic_car=True)
    result = build(evs, idx)
    assert result.data.loc[evs[0].event_id, "SPY"] == pytest.approx(-1.25)
    assert result.data.loc[evs[1].event_id, "SPY"] == pytest.approx(-0.1)
    assert not result.broker_execution_allowed


def test_decision_before_fifth_observed_event_session_fails_closed():
    idx, _, evs = typed()
    with pytest.raises(ValueError, match="mature|cutoff"):
        build(evs, idx, decision=idx[4])


def test_raw_source_horizon_not_five_calendar_days():
    idx, _, evs = typed()
    assert (idx[5] - idx[0]).days > 5  # weekend gap
    result = build(evs, idx, decision=idx[5])
    assert result.last_response_sessions[-1] == idx[5]


def test_legacy_compounded_events_are_not_eligible_for_typed_car():
    idx, r, factors, raw = sample()
    untyped = make_events(raw, r, factors)
    assert untyped[0].response_5d["SPY"] == pytest.approx(-.01)
    with pytest.raises(ValueError, match="typed|family"):
        build(untyped, idx)


def test_fake_numeric_legacy_response_in_typed_event_is_denied():
    idx, _, evs = typed()
    evs[0].response_5d.loc["SPY"] = 0.0
    with pytest.raises(ValueError, match="legacy|mixed"):
        build(evs, idx)


def test_missing_asset_car_is_inconclusive_not_zero():
    idx, r, factors, raw = sample()
    r.iloc[3, 0] = np.nan
    evs = make_events(raw, r, factors, attach_arithmetic_car=True)
    with pytest.raises(ValueError, match="incomplete|finite"):
        build(evs, idx)


def test_duplicate_event_ids_refused_before_row_overwrite():
    idx, _, evs = typed()
    evs[1].event_id = evs[0].event_id
    with pytest.raises(ValueError, match="duplicate|identity"):
        build(evs, idx)


@pytest.mark.parametrize("bad", ["naive", "duplicate", "reverse", "decision_absent"])
def test_invalid_observed_source_clock_fails_closed(bad):
    idx, _, evs = typed()
    decision = idx[5]
    if bad == "naive":
        idx = idx.tz_localize(None)
    elif bad == "duplicate":
        i = idx.to_list()
        i[1] = i[0]
        idx = pd.DatetimeIndex(i)
    elif bad == "reverse":
        idx = idx[::-1]
    elif bad == "decision_absent":
        decision = decision + pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="source|observed|clock"):
        build(evs, idx, decision=decision)


def test_mismatched_asset_order_and_subset_refused():
    idx, _, evs = typed()
    for assets in (["QQQ", "SPY"], ["SPY"], ["SPY", "SPY"]):
        with pytest.raises(ValueError, match="asset"):
            build(evs, idx, assets=assets)


def test_forged_h5_response_end_refused_against_original_session_index():
    idx, _, evs = typed()
    prev = evs[0].typed_car_5d
    evs[0].typed_car_5d = ArithmeticResidualCAR(
        prev.response_schema, prev.event_session, idx[3],
        prev.horizon_source_sessions, prev.abnormal_return_sum,
    )
    with pytest.raises(ValueError, match="mature|source|end"):
        build(evs, idx)


def test_wrong_family_raw_price_object_refused():
    idx, _, evs = typed()
    evs[0].typed_car_5d = SimpleNamespace(
        response_schema="rfa/event-response/raw-price-geometric-h5-decision-exclusive/v1",
        horizon_source_sessions=5,
        event_session=idx[0],
        raw_price_return=pd.Series([0., 0.], index=["SPY", "QQQ"]),
    )
    with pytest.raises((TypeError, ValueError), match="family|typed"):
        build(evs, idx)


def test_output_matrix_is_defensive_copy_and_value_snapshot():
    idx, _, evs = typed()
    record = build(evs, idx)
    before = record.data.copy()
    edited = record.data
    edited.iloc[0, 0] = 9999
    edited.columns = ["FAKE", "QQQ"]
    evs[0].typed_car_5d = None
    pd.testing.assert_frame_equal(record.data, before)
    with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
        record.broker_execution_allowed = True


def test_event_state_after_decision_never_becomes_mature_analog():
    idx, r, factors, raw = sample()
    raw[1]["date"] = idx[6]
    evs = make_events(raw, r, factors, attach_arithmetic_car=True)
    with pytest.raises(ValueError, match="mature|cutoff"):
        build(evs, idx)


def test_no_implicit_zero_event_or_empty_universe():
    idx, _, _ = typed()
    with pytest.raises(ValueError, match="event|source"):
        build_source_mature_car_h5([], ["SPY", "QQQ"], idx, decision_asof=idx[5])
    with pytest.raises(ValueError, match="asset"):
        build_source_mature_car_h5([], [], idx, decision_asof=idx[5])


def test_inconsistent_h1_unknown_cannot_certify_mature_h5_pair():
    idx, _, evs = typed()
    prev = evs[0].typed_car_1d
    evs[0].typed_car_1d = ArithmeticResidualCAR(
        prev.response_schema, prev.event_session, prev.last_observed_session,
        prev.horizon_source_sessions,
        pd.Series([np.nan, 0.03], index=["SPY", "QQQ"]),
    )
    with pytest.raises(ValueError, match="H1|incomplete"):
        build(evs, idx)


def test_future_source_sessions_do_not_change_old_mature_matrix():
    idx, _, evs = typed()
    reference = build(evs, idx, decision=idx[5])
    future_idx = idx.append(pd.DatetimeIndex([idx[-1] + pd.Timedelta(days=1)]))
    new = build(evs, future_idx, decision=idx[5])
    pd.testing.assert_frame_equal(reference.data, new.data)
    assert reference.last_response_sessions == new.last_response_sessions
