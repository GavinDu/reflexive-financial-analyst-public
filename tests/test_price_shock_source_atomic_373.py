"""Atomic source guard for actual Pandas input to the price-shock detector."""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.price_shock_source import validated_price_shock_returns


def marks():
    idx = pd.date_range("2025-01-02", periods=70, freq="B", tz="UTC")
    values = 100 * (1.001 ** np.arange(len(idx)))
    return pd.DataFrame({"VOO": values, "GLD": values * 1.4}, index=idx)


def calc(frame, **kw):
    params = {"z_thresh": 3.0, "min_assets": 1, "merge_days": 2}
    params.update(kw)
    return validated_price_shock_returns(frame, **params)


def test_complete_real_prices_preserve_exact_pct_change_without_mutation():
    original = marks()
    before = original.copy(deep=True)
    result = calc(original)
    pd.testing.assert_frame_equal(original, before)
    pd.testing.assert_frame_equal(result, original.pct_change(fill_method=None))
    assert result.iloc[0].isna().all()
    assert np.isfinite(result.iloc[1:].to_numpy()).all()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0, 0.0])
def test_missing_nonfinite_or_nonpositive_source_mark_is_denied(value):
    frame = marks()
    frame.iloc[10, 0] = value
    with pytest.raises(ValueError, match="finite positive"):
        calc(frame)


def test_unobserved_price_was_silently_forward_filled_by_original_pandas():
    frame = marks()
    frame.iloc[10, 0] = np.nan
    # Model Pandas 2.x historical default without depending on deprecation warnings.
    bad = frame.ffill().pct_change(fill_method=None)
    assert bad.iloc[10, 0] == 0.0
    with pytest.raises(ValueError, match="finite positive"):
        calc(frame)


@pytest.mark.parametrize("kind", ["text", "bool", "duplicate_asset", "duplicate_date", "unsorted", "range", "nat", "same_day"])
def test_invalid_source_geometry_is_denied(kind):
    frame = marks()
    if kind == "text":
        frame["VOO"] = frame["VOO"].astype(str)
    elif kind == "bool":
        frame["VOO"] = True
    elif kind == "duplicate_asset":
        frame.columns = ["VOO", "VOO"]
    elif kind == "duplicate_date":
        ix = frame.index.tolist(); ix[2] = ix[1]; frame.index = ix
    elif kind == "unsorted":
        frame = frame.iloc[::-1]
    elif kind == "range":
        frame.index = pd.RangeIndex(len(frame))
    elif kind == "nat":
        ix = frame.index.tolist(); ix[2] = pd.NaT; frame.index = ix
    else:
        ix = frame.index.tolist(); ix[2] = ix[1] + pd.Timedelta(hours=1); frame.index = ix
    with pytest.raises(ValueError, match="source marks|one observed"):
        calc(frame)


@pytest.mark.parametrize("key,value", [
    ("z_thresh", True), ("z_thresh", 0), ("z_thresh", float("nan")),
    ("z_thresh", float("inf")), ("z_thresh", "3"),
    ("min_assets", True), ("min_assets", 0), ("min_assets", 3),
    ("min_assets", 1.0), ("merge_days", True), ("merge_days", -1),
    ("merge_days", 31), ("merge_days", 1.0),
])
def test_coercive_or_out_of_bounds_policy_is_denied(key, value):
    with pytest.raises(ValueError, match="threshold or grouping"):
        calc(marks(), **{key: value})


def test_overflowed_finite_positive_prices_are_denied_as_derived_returns():
    frame = marks()
    frame.iloc[10, 0] = np.finfo(float).tiny
    frame.iloc[11, 0] = np.finfo(float).max
    with pytest.raises(ValueError, match="derived returns"):
        calc(frame)


def test_true_zero_return_is_observed_not_a_missing_price():
    frame = marks()
    frame.iloc[10, 0] = frame.iloc[9, 0]
    assert calc(frame).iloc[10, 0] == 0.0


def test_naive_research_session_labels_are_allowed_without_attestation():
    frame = marks()
    frame.index = frame.index.tz_localize(None)
    assert np.isfinite(calc(frame).iloc[1:].to_numpy()).all()


def test_real_detector_flags_outlier_without_changing_expected_event_schema():
    from reflexive.research.hidden.events import detect_price_shocks

    frame = marks()
    frame.iloc[-1, :] = frame.iloc[-2, :] * 1.75
    result = detect_price_shocks(frame, min_assets=2, z_thresh=3.0)
    assert len(result) == 1
    assert result[0]["date"] == frame.index[-1]
    assert result[0]["n_assets"] == 2
    assert result[0]["confidence"] == pytest.approx(0.6)
    assert result[0]["source"] == "price_detector"


def test_real_detector_denies_missing_source_before_any_shock_output():
    from reflexive.research.hidden.events import detect_price_shocks

    frame = marks()
    frame.iloc[18, 0] = np.nan
    with pytest.raises(ValueError, match="finite positive"):
        detect_price_shocks(frame, min_assets=2)
