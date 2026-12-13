"""#177: completed observed five-session returns, not missing->0% analogs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.events import (
    EventRecord,
    _forward_response,
    build_event_matrix,
    complete_response,
    make_events,
)
from reflexive.research.hidden.synthetic import synthetic_event
from reflexive.research.hidden.walkforward import (
    summarize_walk_forward,
    walk_forward_event_score,
)


def _neutral():
    idx = pd.bdate_range("2026-10-01", periods=12)
    return pd.DataFrame({
        "GLD": [0.0, 0.01, -0.01, 0.02, 0.0, 0.01,
                0.0, -0.02, 0.01, 0.0, 0.0, 0.0],
        "VOO": [0.0, -0.01, 0.01, 0.0, 0.0, 0.03,
                0.01, 0.0, -0.01, 0.01, 0.0, 0.02],
    }, index=idx)


@pytest.mark.parametrize("edge", [1, 2, 4])
def test_last_four_source_sessions_cannot_be_called_mature_five_day_return(edge):
    neutral = _neutral()
    response = _forward_response(neutral, neutral.index[-edge], 5)
    assert response.isna().all()


def test_exact_five_source_sessions_including_valid_zero_return_are_measured():
    neutral = _neutral()
    date = neutral.index[-5]
    out = _forward_response(neutral, date, 5)
    expected = (1 + neutral.iloc[-5:]).prod() - 1
    pd.testing.assert_series_equal(out, expected.astype(float))
    assert np.isfinite(out.to_numpy()).all()
    zeros = pd.DataFrame(0.0, index=neutral.index, columns=neutral.columns)
    zero = _forward_response(zeros, date, 5)
    assert zero.eq(0.0).all()


def test_single_missing_neutral_asset_is_nan_not_a_flat_return():
    neutral = _neutral()
    neutral.loc[neutral.index[-3], "GLD"] = np.nan
    out = _forward_response(neutral, neutral.index[-5], 5)
    assert np.isnan(out["GLD"])
    assert np.isfinite(out["VOO"])


def _event(i, values, *, date=None):
    neutral = _neutral()
    idx = neutral.index[0] if date is None else date
    return EventRecord(
        event_id=f"e{i}", date=idx, label="synthetic",
        event_type="synthetic", response_5d=pd.Series(values),
        response_1d=pd.Series({"GLD": 0.0, "VOO": 0.0}),
        factor_state=pd.Series({"LF1": float(i)}),
        confidence=0.8,
    )


def test_all_missing_and_partially_missing_analogs_do_not_synthesize_zero():
    current = pd.Series({"LF1": 0.5})
    for values in ({"GLD": np.nan, "VOO": np.nan},
                   {"GLD": 0.04, "VOO": np.nan}):
        events = [_event(1, values), _event(2, values)]
        with pytest.raises(ValueError, match="incomplete historical event/asset"):
            synthetic_event(current, events, ["GLD", "VOO"], horizon="5d")
        assert not complete_response(events[0], ["GLD", "VOO"], "5d")


def test_valid_complete_analogs_preserve_deterministic_non_authorizing_math():
    current = pd.Series({"LF1": 0.5})
    a = _event(1, {"GLD": 0.02, "VOO": 0.01})
    b = _event(2, {"GLD": -0.02, "VOO": 0.04})
    result = synthetic_event(current, [a, b], ["GLD", "VOO"], horizon="5d")
    another = synthetic_event(current, [a, b], ["GLD", "VOO"], horizon="5d")
    pd.testing.assert_series_equal(result["response"], another["response"])
    assert np.isfinite(result["response"].to_numpy()).all()
    assert result["ess"] > 0
    assert complete_response(a, ["GLD", "VOO"], "5d")


def test_explicit_horizon_does_not_silently_convert_21d_to_1d():
    with pytest.raises(ValueError, match="unsupported"):
        build_event_matrix([_event(1, {"GLD": .03, "VOO": .02})],
                           ["GLD", "VOO"], horizon="21d")
    with pytest.raises(ValueError, match="forecast/analog alignment"):
        walk_forward_event_score(
            _neutral(), "GLD", horizon=21, step=21,
            min_events=2, min_assets=2, n_factors=1)


def test_make_events_exposes_immaturity_in_response_without_inventing_zero():
    neutral = _neutral()
    fac = pd.DataFrame({"LF1": np.arange(len(neutral), dtype=float)},
                       index=neutral.index)
    items = make_events(
        [{"date": neutral.index[-1], "label": "last"},
         {"date": neutral.index[-5], "label": "mature"}],
        neutral, fac)
    assert len(items) == 2
    assert items[0].response_5d.isna().all()
    assert complete_response(items[1], ["GLD", "VOO"], "5d")


def test_no_mature_event_candidates_yield_typed_inconclusive_oos_frame():
    dates = _neutral().index
    close = pd.DataFrame({
        "GLD": np.linspace(100.0, 110.0, len(dates)),
        "VOO": np.linspace(150.0, 155.0, len(dates)),
    }, index=dates)
    result = walk_forward_event_score(
        close, "GLD", horizon=5, step=5, n_factors=1,
        min_events=1, min_assets=2)
    assert result.empty
    assert pd.api.types.is_datetime64_any_dtype(result["date"])
    assert pd.api.types.is_numeric_dtype(result["ll_gain"])
    summary = summarize_walk_forward(result)
    assert summary["n_folds"] == 0
    assert summary["verdict"] == "INCONCLUSIVE (no OOS folds)"
    assert summary["broker_execution_allowed"] is False
