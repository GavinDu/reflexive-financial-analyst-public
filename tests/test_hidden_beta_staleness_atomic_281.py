"""#281: a valid historical beta must eventually expire, never carry forever."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.factors import (
    beta_at,
    estimate_betas,
    factor_neutral_returns,
)


def source(n=90):
    rng = np.random.default_rng(281)
    dates = pd.bdate_range("2025-01-02", periods=n, tz="UTC")
    f = pd.DataFrame({"LF1": rng.normal(size=n)}, index=dates)
    r = pd.DataFrame({"GLD": .02 * f["LF1"].to_numpy() + rng.normal(0, .01, n),
                      "VOO": .01 * f["LF1"].to_numpy() + rng.normal(0, .01, n)}, index=dates)
    return r, f


def failed_after_first_valid(n=90):
    r, f = source(n)
    # Last valid OLS can fit at source session index 27 (all prior 20 observed).
    f.loc[f.index[27]:, "LF1"] = np.nan
    return r, f


def est(r, f, age=21, step=1):
    return estimate_betas(r, f, window=20, step=step,
                          min_periods=10, max_age_sessions=age)


def test_finite_default_ttl_refuses_stale_valid_beta():
    r, f = failed_after_first_valid()
    result = estimate_betas(r, f, window=20, step=1, min_periods=10)
    gl = result["GLD"]
    assert gl.iloc[27, 0] == pytest.approx(gl.iloc[28, 0])
    assert gl.iloc[48, 0] == pytest.approx(gl.iloc[27, 0])  # 21 later observed sessions
    assert np.isnan(gl.iloc[49, 0])  # 22 sessions later
    assert gl.iloc[49:].isna().all().all()
    assert beta_at(result, "GLD", r.index[48]) is not None
    assert beta_at(result, "GLD", r.index[49]) is None


@pytest.mark.parametrize("age", [0, 1, 2, 10, 21])
def test_explicit_ttl_expires_after_exact_number_of_observed_sessions(age):
    r, f = failed_after_first_valid()
    gl = est(r, f, age=age)["GLD"]
    assert np.isfinite(gl.iloc[27, 0])
    assert np.isfinite(gl.iloc[27 + age, 0])
    assert np.isnan(gl.iloc[28 + age, 0])


@pytest.mark.parametrize("bad", [True, False, -1, 253, None, 21.0, "21", np.int64(21), np.inf])
def test_ttl_policy_rejects_coerced_unbounded_or_missing_values(bad):
    r, f = source()
    with pytest.raises(ValueError, match="max_age_sessions"):
        est(r, f, age=bad)


def test_future_good_fit_reactivates_after_ttl_gap():
    r, f = source()
    f.iloc[27:57] = np.nan
    gl = est(r, f, age=2)["GLD"]
    assert gl.iloc[30:77].isna().all().all()  # first next full 20-window fit at 77
    assert np.isfinite(gl.iloc[77, 0])
    assert np.isfinite(gl.iloc[78, 0])


def test_default_step_21_does_not_expire_just_before_next_scheduled_fit():
    r, f = source(160)
    gl = estimate_betas(r, f, window=126, step=21, min_periods=63)["GLD"]
    assert gl.iloc[:126].isna().all().all()
    assert np.isfinite(gl.iloc[146, 0])  # age=20
    assert np.isfinite(gl.iloc[147, 0])  # newly fit
    assert np.isfinite(gl.iloc[-1, 0])


def test_gap_exceeding_ttl_between_scheduled_fits_is_not_exposure():
    r, f = source(60)
    gl = est(r, f, age=2, step=5)["GLD"]
    assert np.isfinite(gl.iloc[20:23, 0]).all()
    assert gl.iloc[23:25].isna().all().all()
    assert np.isfinite(gl.iloc[25, 0])


def test_no_initial_fit_and_single_observed_source_never_invent_exposure():
    r, f = source(15)
    gl = est(r, f, age=2)["GLD"]
    assert gl.isna().all().all()


def test_expiry_is_source_row_count_not_elapsed_calendar_days():
    r, f = failed_after_first_valid()
    # Move a later observed session by a month without introducing a new
    # source-observed row. Age is still counted by observed source sessions.
    i = 30
    idx = list(r.index)
    idx[i] = idx[i] + pd.Timedelta(hours=1)
    new = pd.DatetimeIndex(idx)
    assert new.is_monotonic_increasing
    r.index, f.index = new, new
    gl = est(r, f, age=2)["GLD"]
    assert np.isfinite(gl.iloc[29, 0])
    assert np.isnan(gl.iloc[30, 0])


def test_inputs_untouched_and_expired_beta_remains_unknown_in_residual():
    r, f = failed_after_first_valid()
    orig_r, orig_f = r.copy(deep=True), f.copy(deep=True)
    estimated = est(r, f, age=2)
    pd.testing.assert_frame_equal(r, orig_r)
    pd.testing.assert_frame_equal(f, orig_f)
    # Residual consumes only validated betas, so after expiry it cannot
    # manufacture a factor-neutral return from a stale exposure.
    complete_factors = f.ffill()
    complete_factors.iloc[:1] = complete_factors.iloc[1].to_numpy()
    resid = factor_neutral_returns(r, estimated, complete_factors, n_factors=1)
    assert np.isnan(resid.iloc[30]["GLD"])
    assert np.isfinite(resid.iloc[27]["GLD"])
