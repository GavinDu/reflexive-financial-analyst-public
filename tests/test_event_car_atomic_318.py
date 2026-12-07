"""#318: source-observed additive CAR is not a compounded price return."""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.event_car import (
    ArithmeticResidualCAR,
    cumulative_arithmetic_event_residual,
)


def residuals(n=8):
    times = pd.bdate_range("2026-01-05", periods=n, tz="UTC")
    return pd.DataFrame({"A": np.zeros(n), "B": np.zeros(n)}, index=times)


def test_valid_minus_115_percent_abnormal_residual_is_not_rejected_as_price():
    src = residuals()
    src.loc[src.index[2], "A"] = -1.15
    result = cumulative_arithmetic_event_residual(src, src.index[2])
    assert result.abnormal_return_sum["A"] == pytest.approx(-1.15)
    assert result.mature_all_assets is True
    assert result.response_schema == "rfa/event-response/arithmetic-residual-car/v1"
    assert result.source_first_known_attested is False
    assert result.broker_execution_allowed is False
    assert result.promotion_authorized is False


def test_opposed_daily_abnormal_returns_cancel_additively_not_geometrically():
    src = residuals()
    src.loc[src.index[0], "A"] = 0.10
    src.loc[src.index[1], "A"] = -0.10
    out = cumulative_arithmetic_event_residual(src, src.index[0])
    assert out.abnormal_return_sum["A"] == pytest.approx(0.0)
    assert (1.1 * .9 - 1) == pytest.approx(-.01)  # this IS NOT CAR
    assert out.event_session == src.index[0]
    assert out.last_observed_session == src.index[4]


@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_five_inclusive_rows_are_not_five_calendar_days(rank):
    src = residuals()
    src.loc[:, "A"] = 0.01
    out = cumulative_arithmetic_event_residual(src, src.index[rank])
    assert out.abnormal_return_sum["A"] == pytest.approx(.05)
    assert out.last_observed_session == src.index[rank + 4]
    assert (out.last_observed_session - src.index[rank]).days >= 4


def test_partial_five_source_rows_are_unknown_not_zero_or_truncated():
    src = residuals()
    out = cumulative_arithmetic_event_residual(src, src.index[4])
    assert out.last_observed_session is None
    assert out.abnormal_return_sum.isna().all()
    assert not out.mature_all_assets


def test_missing_one_asset_preserves_other_complete_asset():
    src = residuals()
    src.loc[src.index[2], "A"] = np.nan
    src.loc[:, "B"] = 0.05
    out = cumulative_arithmetic_event_residual(src, src.index[0])
    assert np.isnan(out.abnormal_return_sum["A"])
    assert out.abnormal_return_sum["B"] == pytest.approx(.25)
    assert out.last_observed_session == src.index[4]
    assert not out.mature_all_assets


def test_one_session_cumulative_car_uses_event_row_only():
    src = residuals()
    src.loc[src.index[4], "A"] = -1.2
    out = cumulative_arithmetic_event_residual(src, src.index[4], horizon_source_sessions=1)
    assert out.abnormal_return_sum["A"] == pytest.approx(-1.2)
    assert out.last_observed_session == src.index[4]


@pytest.mark.parametrize("bad", [0, True, 2, 21, "5", None])
def test_unmodeled_or_coercive_horizon_refused(bad):
    src = residuals()
    with pytest.raises(ValueError, match="1 or 5"):
        cumulative_arithmetic_event_residual(src, src.index[0], horizon_source_sessions=bad)


@pytest.mark.parametrize("bad", ["naive", "duplicate", "boolean", "infinity", "event_absent"])
def test_invalid_source_clock_or_measurement_fails_closed(bad):
    src = residuals()
    event = src.index[0]
    if bad == "naive":
        src.index = src.index.tz_localize(None)
    elif bad == "duplicate":
        idx = src.index.to_list()
        idx[1] = idx[0]
        src.index = pd.DatetimeIndex(idx)
    elif bad == "boolean":
        src["A"] = src["A"] > 0
    elif bad == "infinity":
        src.iloc[1, 0] = float("inf")
    else:
        event = src.index[-1] + pd.Timedelta(days=10)
    with pytest.raises((TypeError, ValueError)):
        cumulative_arithmetic_event_residual(src, event)


def test_source_nonmutation_and_schema_not_tradeable():
    src = residuals()
    unchanged = src.copy(deep=True)
    out = cumulative_arithmetic_event_residual(src, src.index[0])
    assert isinstance(out, ArithmeticResidualCAR)
    pd.testing.assert_frame_equal(src, unchanged)
    assert out.response_schema.endswith("arithmetic-residual-car/v1")
    assert not out.broker_execution_allowed


def test_later_unobserved_infinity_cannot_rewrite_earlier_mature_car():
    src = residuals()
    src.loc[:src.index[4], "A"] = 0.03
    original = cumulative_arithmetic_event_residual(src, src.index[0])
    src.iloc[7, 0] = float("inf")  # future beyond source response horizon
    changed = cumulative_arithmetic_event_residual(src, src.index[0])
    assert changed.abnormal_return_sum["A"] == original.abnormal_return_sum["A"]
    assert changed.last_observed_session == original.last_observed_session
    with pytest.raises(ValueError, match="cannot be infinite"):
        cumulative_arithmetic_event_residual(src, src.index[3])
