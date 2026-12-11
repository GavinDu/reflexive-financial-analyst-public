"""Owned array conversion preserves unknown CAR cells under pandas Copy-on-Write."""
from contextlib import nullcontext

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.event_car import (
    cumulative_arithmetic_event_residual as car,
)


@pytest.fixture(autouse=True)
def cow_enabled():
    # pandas 3 already enforces Copy-on-Write; do not touch its deprecated option.
    context = pd.option_context("mode.copy_on_write", True) if int(pd.__version__.split(".")[0]) < 3 else nullcontext()
    with context:
        yield


def frame():
    index = pd.bdate_range("2026-11-02", periods=7, tz="UTC")
    return pd.DataFrame({"SPY": [.01] * len(index), "GLD": [.02] * len(index)}, index=index)


@pytest.mark.parametrize("layout", ["single", "nullable", "object", "mixed"])
def test_missing_cell_is_unknown_without_mutating_source(layout):
    source = frame()
    source.loc[source.index[2], "SPY"] = np.nan
    if layout == "nullable":
        source = source.astype("Float64")
    elif layout == "object":
        source = source.astype(object)
    elif layout == "mixed":
        source["SPY"] = source["SPY"].astype(object)
    before = source.copy(deep=True)
    result = car(source, source.index[0])
    assert np.isnan(result.abnormal_return_sum["SPY"])
    assert result.abnormal_return_sum["GLD"] == pytest.approx(.10)
    assert not result.mature_all_assets
    pd.testing.assert_frame_equal(source, before)
    edited = result.abnormal_return_sum
    edited.loc["SPY"] = 0.
    assert np.isnan(result.abnormal_return_sum["SPY"])


def test_all_missing_window_is_not_zero():
    source = frame()
    source.iloc[:5, :] = np.nan
    result = car(source, source.index[0])
    assert result.abnormal_return_sum.isna().all()
    assert result.last_observed_session == source.index[4]
    assert not result.mature_all_assets


@pytest.mark.parametrize("bad", [True, "0.01"])
def test_owned_arrays_reject_non_numeric_corruption_types(bad):
    source = frame().astype(object)
    source.iloc[2, 0] = bad
    with pytest.raises(TypeError, match="numeric"):
        car(source, source.index[0])


def test_owned_arrays_reject_nonfinite_numeric_corruption():
    source = frame().astype(object)
    source.iloc[2, 0] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        car(source, source.index[0])


def test_future_corrupt_cell_does_not_rewrite_mature_result():
    source = frame()
    original = car(source, source.index[0])
    source["SPY"] = source["SPY"].astype(object)
    source.iloc[-1, 0] = "future corruption"
    later = car(source, source.index[0])
    pd.testing.assert_series_equal(original.abnormal_return_sum, later.abnormal_return_sum)
