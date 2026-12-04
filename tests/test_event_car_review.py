"""Skeptical reviewer regression tests for independent #318 CAR helper."""

from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.event_car import (
    ArithmeticResidualCAR,
)
from reflexive.research.hidden.event_car import (
    cumulative_arithmetic_event_residual as car,
)


def src():
    index = pd.bdate_range("2026-01-05", periods=8, tz="UTC")
    return pd.DataFrame(
        {"A": [0.10, -0.10, 0, 0, 0, 0, 0, 0], "B": [0.03] * 8},
        index=index,
    )


def test_outside_window_malformed_revision_preserves_past_evidence():
    panel = src()
    event = panel.index[0]
    expected = car(panel, event)
    # Regression: future corruption upcasts the *entire* column to object.
    panel["A"] = panel["A"].astype(object)
    panel.iloc[-1, 0] = "a fabricated news-to-return value"
    observed = car(panel, event)
    pd.testing.assert_series_equal(
        observed.abnormal_return_sum, expected.abnormal_return_sum
    )
    assert observed.last_observed_session == expected.last_observed_session


def test_in_window_coercive_str_is_refused_despite_future_tolerance():
    panel = src()
    panel["A"] = panel["A"].astype(object)
    panel.iloc[3, 0] = "0.05"
    with pytest.raises(ValueError, match="measured numeric"):
        car(panel, panel.index[0])


def test_in_window_boolean_and_nested_payload_fail_closed():
    for bad in (True, False, ["malicious"], {"value": 0.1}, complex(1, 2)):
        panel = src()
        panel["A"] = panel["A"].astype(object)
        panel.at[panel.index[1], "A"] = bad
        with pytest.raises(ValueError, match="measured numeric"):
            car(panel, panel.index[0])


def test_missing_numeric_nan_stays_unknown_only_for_affected_asset():
    panel = src()
    panel.iloc[1, 0] = np.nan
    result = car(panel, panel.index[0])
    assert np.isnan(result.abnormal_return_sum["A"])
    assert result.abnormal_return_sum["B"] == pytest.approx(0.15)


def test_flags_cannot_be_passed_to_public_constructor():
    panel = src()
    obj = car(panel, panel.index[0])
    assert obj.broker_execution_allowed is False
    assert obj.source_first_known_attested is False
    with pytest.raises(TypeError):
        ArithmeticResidualCAR(
            obj.response_schema,
            obj.event_session,
            obj.last_observed_session,
            obj.horizon_source_sessions,
            obj.abnormal_return_sum,
            broker_execution_allowed=True,
        )
    with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
        obj.broker_execution_allowed = True


def test_arithmetic_car_valid_negative_residual_and_inclusive_maturity():
    panel = src()
    panel.iloc[0, 0] = -1.15
    result = car(panel, panel.index[0])
    assert result.abnormal_return_sum["A"] == pytest.approx(-1.25)
    assert result.last_observed_session == panel.index[4]
    assert car(panel, panel.index[4]).last_observed_session is None


def test_future_inf_preserves_mature_event_but_inwindow_inf_rejected():
    panel = src()
    original = car(panel, panel.index[0])
    panel.iloc[-1, 0] = np.inf
    pd.testing.assert_series_equal(
        car(panel, panel.index[0]).abnormal_return_sum,
        original.abnormal_return_sum,
    )
    with pytest.raises(ValueError, match="infinite"):
        car(panel, panel.index[3])


def test_numeric_type_and_window_overflow_rejected():
    panel = src()
    panel.iloc[0, 0] = 1e308
    panel.iloc[1, 0] = 1e308
    with pytest.raises(ValueError, match="overflowed"):
        car(panel, panel.index[0])
