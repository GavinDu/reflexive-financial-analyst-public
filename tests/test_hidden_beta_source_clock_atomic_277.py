"""#277 trailing beta must not confuse source-clock positions with identities."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.factors import estimate_betas


def _source(n=50):
    rng = np.random.default_rng(277)
    dates = pd.bdate_range("2025-10-01", periods=n, tz="UTC")
    f = pd.DataFrame({"LF1": rng.normal(0, 1, n)}, index=dates)
    r = pd.DataFrame({
        "GLD": 0.001 + .02 * f["LF1"].to_numpy() + rng.normal(0, .005, n),
        "VOO": .002 + .01 * f["LF1"].to_numpy() + rng.normal(0, .003, n),
    }, index=dates)
    return r, f


def _fit(r, f, **settings):
    return estimate_betas(r, f, window=20, step=1, min_periods=10, **settings)


def test_aligned_typed_source_produces_trailing_only_finite_beta_and_does_not_mutate():
    r, f = _source()
    before = deepcopy((r, f))
    beta = _fit(r, f)
    assert beta["GLD"].iloc[:20].isna().all().all()
    assert beta["VOO"].iloc[:20].isna().all().all()
    assert np.isfinite(beta["GLD"].iloc[20:].to_numpy()).all()
    assert np.isfinite(beta["VOO"].iloc[20:].to_numpy()).all()
    pd.testing.assert_frame_equal(r, before[0])
    pd.testing.assert_frame_equal(f, before[1])


def test_future_factor_shock_does_not_rewrite_already_fitted_beta():
    r, f = _source()
    prior = _fit(r, f)
    later = f.copy(deep=True)
    later.iloc[30:, 0] *= -2000
    changed = _fit(r, later)
    pd.testing.assert_frame_equal(prior["GLD"].iloc[:30], changed["GLD"].iloc[:30])
    assert not prior["GLD"].iloc[45:].equals(changed["GLD"].iloc[45:])


@pytest.mark.parametrize("change", ["shift", "reversed", "duplicate", "missing", "badfactor", "badreturn"])
def test_wrong_source_identity_must_be_rejected_before_positional_ols(change):
    r, f = _source()
    if change == "shift":
        f.index += pd.Timedelta(days=1)
    elif change == "reversed":
        f = f.iloc[::-1]
    elif change == "duplicate":
        f.index = pd.DatetimeIndex([f.index[0]] * len(f))
    elif change == "missing":
        f = f.iloc[:-1]
    elif change == "badfactor":
        f.columns = [True]
    else:
        r.columns = ["GLD", "GLD"]
    with pytest.raises(ValueError, match="aligned ordered"):
        _fit(r, f)


@pytest.mark.parametrize("change", ["boolean-factor", "text-factor", "boolean-return", "text-return"])
def test_coercive_numeric_like_sources_are_not_valid_evidence(change):
    r, f = _source()
    if change == "boolean-factor":
        f["LF1"] = f["LF1"] > 0
    elif change == "text-factor":
        f["LF1"] = f["LF1"].astype(str)
    elif change == "boolean-return":
        r["GLD"] = r["GLD"] > 0
    else:
        r["GLD"] = r["GLD"].astype(str)
    with pytest.raises(ValueError, match="typed numeric"):
        _fit(r, f)


@pytest.mark.parametrize("bad", [True, False, 0, -1, "20", 20.0, None])
def test_window_requires_real_integer_not_boolean_or_coerced(bad):
    r, f = _source()
    with pytest.raises(ValueError, match="integer window"):
        estimate_betas(r, f, window=bad, step=1, min_periods=10)


@pytest.mark.parametrize("bad", [True, False, 0, -1, "1", 1.0, None])
def test_step_requires_real_positive_integer(bad):
    r, f = _source()
    with pytest.raises(ValueError, match="integer window"):
        estimate_betas(r, f, window=20, step=bad, min_periods=10)


@pytest.mark.parametrize("bad", [True, False, 0, -1, 2, 21, "10", 10.0, None])
def test_min_periods_requires_at_least_predictors_plus_intercept_and_extra_sample(bad):
    r, f = _source()
    with pytest.raises(ValueError, match="integer window"):
        estimate_betas(r, f, window=20, step=1, min_periods=bad)


def test_missing_return_is_not_imputed_to_zero_and_remaining_window_still_estimable():
    r, f = _source()
    r.iloc[5, 0] = np.nan
    beta = _fit(r, f)
    assert beta["GLD"].iloc[:20].isna().all().all()
    assert np.isfinite(beta["GLD"].iloc[20:].to_numpy()).all()


def test_missing_factor_delays_fit_until_complete_window_exists():
    r, f = _source()
    f.iloc[18, 0] = np.nan
    beta = _fit(r, f)
    assert beta["GLD"].iloc[:39].isna().all().all()
    assert np.isfinite(beta["GLD"].iloc[39:].to_numpy()).all()


@pytest.mark.parametrize("place", ["returns", "factors"])
def test_infinite_source_is_not_treated_as_nan_or_fitted(place):
    r, f = _source()
    if place == "returns":
        r.iloc[3, 0] = np.inf
    else:
        f.iloc[3, 0] = -np.inf
    with pytest.raises(ValueError, match="infinite measurements"):
        _fit(r, f)
