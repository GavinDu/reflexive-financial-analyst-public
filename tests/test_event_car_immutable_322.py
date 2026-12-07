"""#322 principal-quant tests: research CAR output is a stable value snapshot."""
from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.event_car import ArithmeticResidualCAR
from reflexive.research.hidden.event_car import (
    cumulative_arithmetic_event_residual as car,
)


def data():
    idx = pd.bdate_range("2026-01-05", periods=8, tz="UTC")
    return pd.DataFrame({"SPY": [0.10, -0.10] + [0.] * 6,
                         "QQQ": [0.02] * 8}, index=idx)


def test_returned_series_value_mutation_cannot_change_snapshot():
    panel = data()
    result = car(panel, panel.index[0])
    modified = result.abnormal_return_sum
    modified.iloc[0] = 10_000.0
    assert result.abnormal_return_sum["SPY"] == pytest.approx(0)
    assert result.abnormal_return_sum["QQQ"] == pytest.approx(0.10)
    assert result.mature_all_assets


def test_returned_series_index_mutation_cannot_change_asset_identity():
    panel = data()
    result = car(panel, panel.index[0])
    mutated = result.abnormal_return_sum
    mutated.index = ["IMPERSONATED", "QQQ"]
    assert list(result.abnormal_return_sum.index) == ["SPY", "QQQ"]


def test_caller_supplied_series_mutation_cannot_change_constructed_record():
    panel = data()
    original = car(panel, panel.index[0])
    supplied = original.abnormal_return_sum
    direct = ArithmeticResidualCAR(original.response_schema, original.event_session,
                                   original.last_observed_session,
                                   original.horizon_source_sessions, supplied)
    supplied.iloc[0] = -123456.0
    supplied.index = ["FAKE", "QQQ"]
    assert direct.abnormal_return_sum["SPY"] == pytest.approx(0)
    assert direct.mature_all_assets


def test_missing_asset_maturity_cannot_be_forged_via_series_read():
    panel = data()
    panel.loc[panel.index[1], "SPY"] = np.nan
    result = car(panel, panel.index[0])
    assert not result.mature_all_assets
    edited = result.abnormal_return_sum
    edited.loc["SPY"] = 0.0
    assert np.isnan(result.abnormal_return_sum.loc["SPY"])
    assert not result.mature_all_assets


def test_source_revisions_after_event_window_and_snapshot_immutable():
    panel = data()
    result = car(panel, panel.index[0])
    panel.iloc[-1, 0] = -800.0
    earlier = car(panel, panel.index[0])
    pd.testing.assert_series_equal(result.abnormal_return_sum,
                                   earlier.abnormal_return_sum)
    panel.iloc[0, 0] = 0.93
    assert result.abnormal_return_sum["SPY"] == pytest.approx(0)


def test_frozen_slots_prevent_assigning_to_stored_values_and_flags():
    panel = data()
    result = car(panel, panel.index[0])
    with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
        result._values = (123,)
    with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
        result.broker_execution_allowed = True
    assert result.broker_execution_allowed is False
    assert result.source_first_known_attested is False


@pytest.mark.parametrize("bad", [True, "1", float("inf"), float("-inf"), 1 + 0j])
def test_direct_constructor_denies_coercive_or_infinite_measurements(bad):
    panel = data()
    baseline = car(panel, panel.index[0])
    given = baseline.abnormal_return_sum.astype(object)
    given.iloc[0] = bad
    with pytest.raises((TypeError, ValueError), match="numeric|finite|measurement"):
        ArithmeticResidualCAR(baseline.response_schema, baseline.event_session,
                              baseline.last_observed_session,
                              baseline.horizon_source_sessions, given)


def test_direct_constructor_refuses_incorrect_response_family():
    panel = data()
    baseline = car(panel, panel.index[0])
    with pytest.raises(ValueError, match="schema|CAR"):
        ArithmeticResidualCAR("RAW_PRICE_H5", baseline.event_session,
                              baseline.last_observed_session,
                              baseline.horizon_source_sessions,
                              baseline.abnormal_return_sum)


def test_partial_window_cannot_claim_measured_CAR_with_no_maturity():
    panel = data()
    baseline = car(panel, panel.index[4])
    assert baseline.last_observed_session is None
    with pytest.raises(ValueError, match="partial|unknown|immature"):
        ArithmeticResidualCAR(baseline.response_schema, baseline.event_session,
                              None, baseline.horizon_source_sessions,
                              pd.Series([0.0, np.nan], index=["SPY", "QQQ"]))
