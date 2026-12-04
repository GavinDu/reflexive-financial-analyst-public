"""#279: globally identifiable PCA is not necessarily locally OLS identifiable."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.factors import estimate_betas


def _clock(n=60):
    return pd.bdate_range("2025-01-02", periods=n, tz="UTC")


def _run(r, f):
    return estimate_betas(r, f, window=20, step=1, min_periods=10)


def test_perfectly_collinear_two_factor_window_cannot_create_pseudoinverse_beta():
    index = _clock()
    x = np.linspace(-1.0, 1.0, len(index))
    f = pd.DataFrame({"LF1": x, "LF2": x * 2}, index=index)
    r = pd.DataFrame({"GLD": x * .02, "VOO": x * -.01}, index=index)
    beta = _run(r, f)
    assert beta["GLD"].isna().all().all()
    assert beta["VOO"].isna().all().all()


@pytest.mark.parametrize("epsilon", [0.0, 1e-14, 1e-12, 1e-10])
def test_almost_collinear_local_design_is_unidentified_not_small_fake_beta(epsilon):
    rng = np.random.default_rng(279)
    index = _clock()
    x = rng.normal(size=len(index))
    f = pd.DataFrame({"LF1": x, "LF2": x * 2 + epsilon * rng.normal(size=len(index))}, index=index)
    r = pd.DataFrame({"GLD": rng.normal(size=len(index))}, index=index)
    beta = _run(r, f)
    assert beta["GLD"].isna().all().all()


def test_constant_one_factor_with_intercept_is_not_measured_exposure():
    index = _clock()
    f = pd.DataFrame({"LF1": np.ones(len(index)) * 0.5}, index=index)
    r = pd.DataFrame({"GLD": np.linspace(.01, .02, len(index))}, index=index)
    assert _run(r, f)["GLD"].isna().all().all()


def test_trailing_window_rank_matures_only_after_new_identifiable_factor_rows():
    rng = np.random.default_rng(27911)
    index = _clock()
    x = rng.normal(size=len(index))
    y = 2 * x
    y[25:] = rng.normal(size=len(index) - 25)
    f = pd.DataFrame({"LF1": x, "LF2": y}, index=index)
    r = pd.DataFrame({"GLD": 0.015 * x + 0.002 * y}, index=index)
    beta = _run(r, f)["GLD"]
    assert beta.iloc[:26].isna().all().all()
    assert np.isfinite(beta.iloc[35:].to_numpy()).all()


def test_valid_full_rank_two_factor_sliding_design_yields_expected_betas():
    rng = np.random.default_rng(27917)
    index = _clock()
    x = rng.normal(size=len(index))
    y = rng.normal(size=len(index))
    f = pd.DataFrame({"LF1": x, "LF2": y}, index=index)
    r = pd.DataFrame({"GLD": .004 + .025*x - .010*y,
                      "VOO": -.005 + .012*x + .018*y}, index=index)
    original_f, original_r = f.copy(deep=True), r.copy(deep=True)
    beta = _run(r, f)
    assert beta["GLD"].iloc[:20].isna().all().all()
    np.testing.assert_allclose(beta["GLD"].iloc[35].to_numpy(), [.025, -.010], atol=1e-12)
    np.testing.assert_allclose(beta["VOO"].iloc[35].to_numpy(), [.012, .018], atol=1e-12)
    pd.testing.assert_frame_equal(original_f, f)
    pd.testing.assert_frame_equal(original_r, r)


def test_missing_asset_returns_cannot_rescue_a_dependent_regression():
    index = _clock()
    x = np.linspace(-1, 1, len(index))
    f = pd.DataFrame({"LF1": x, "LF2": x}, index=index)
    r = pd.DataFrame({"GLD": x * .01, "VOO": x * .02}, index=index)
    r.loc[r.index[1:11], "GLD"] = np.nan
    beta = _run(r, f)
    assert beta["GLD"].isna().all().all()
    assert beta["VOO"].isna().all().all()
