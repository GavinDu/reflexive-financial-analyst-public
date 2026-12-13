"""#219 — missing beta evidence must never become an observed zero exposure."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.factors import estimate_betas, factor_neutral_returns


def _example():
    idx = pd.bdate_range("2026-01-02", periods=5)
    returns = pd.DataFrame({
        "GLD": [0.01, 0.02, 0.03, 0.04, 0.01],
        "VOO": [0.02, 0.01, 0.02, 0.01, 0.03],
    }, index=idx)
    factors = pd.DataFrame({
        "LF1": [1.0, -1.0, 0.5, -0.5, 1.0],
        "LF2": [0.5, 0.25, 0.5, -0.5, 0.0],
    }, index=idx)
    gl = pd.DataFrame({
        "LF1": [np.nan, np.nan, 0.2, 0.2, 0.0],
        "LF2": [np.nan, np.nan, np.nan, 0.1, 0.0],
    }, index=idx)
    vo = pd.DataFrame({"LF1": [0.0] * 5, "LF2": [0.0] * 5}, index=idx)
    return returns, factors, {"GLD": gl, "VOO": vo}


def test_rolling_unknown_and_partial_beta_do_not_become_zero():
    r, f, betas = _example()
    before = (deepcopy(r), deepcopy(f), deepcopy(betas))
    outcome = factor_neutral_returns(r, betas, f, n_factors=2)
    assert outcome["GLD"].iloc[:3].isna().all()
    # Both components exist only from the fourth observed source session.
    expected = r["GLD"].iloc[3] - (0.2 * -0.5 + 0.1 * -0.5)
    assert outcome["GLD"].iloc[3] == pytest.approx(expected)
    assert outcome["GLD"].iloc[4] == pytest.approx(r["GLD"].iloc[4])
    pd.testing.assert_frame_equal(r, before[0])
    pd.testing.assert_frame_equal(f, before[1])
    for asset in betas:
        pd.testing.assert_frame_equal(betas[asset], before[2][asset])


def test_real_zero_exposure_is_not_treated_as_missing():
    r, f, betas = _example()
    measured = factor_neutral_returns(r, betas, f, n_factors=2)
    pd.testing.assert_series_equal(
        measured["VOO"], r["VOO"], check_names=True)


def test_missing_beta_asset_is_unknown_not_raw_return():
    r, f, betas = _example()
    del betas["GLD"]
    measured = factor_neutral_returns(r, betas, f)
    assert measured["GLD"].isna().all()
    assert np.isfinite(measured["VOO"].to_numpy()).all()


def test_real_rolling_warmup_never_emits_unidentified_factor_residual():
    rng = np.random.default_rng(219)
    idx = pd.bdate_range("2024-01-02", periods=160)
    rets = pd.DataFrame({
        "GLD": rng.normal(0.0, 0.01, len(idx)),
        "VOO": rng.normal(0.0, 0.01, len(idx)),
    }, index=idx)
    factor = pd.DataFrame({"LF1": rng.normal(0.0, 1, len(idx))}, index=idx)
    betas = estimate_betas(rets, factor, window=126, step=21, min_periods=63)
    neutral = factor_neutral_returns(rets, betas, factor)
    assert neutral.iloc[:126].isna().all().all()
    assert np.isfinite(neutral.iloc[126:].to_numpy()).all()


@pytest.mark.parametrize("bad", [0, -1, 3, True, False, 1.5, "1", None])
def test_factor_count_must_be_explicit_and_integer(bad):
    r, f, betas = _example()
    with pytest.raises(ValueError, match="supported integer"):
        factor_neutral_returns(r, betas, f, n_factors=bad)


@pytest.mark.parametrize("case,reason", [
    ("bad_dates", "aligned ordered"),
    ("dupe_asset", "aligned ordered"),
    ("bad_factor_clock", "aligned ordered"),
    ("bad_factor_text", "numeric measurements"),
    ("bad_factor_bool", "numeric measurements"),
    ("bad_factor_inf", "complete finite"),
    ("bad_return_nan", "complete finite"),
    ("unknown_beta_asset", "unknown assets"),
    ("beta_wrong_dates", "index/columns/types"),
    ("beta_missing_factor", "index/columns/types"),
    ("beta_text", "index/columns/types"),
    ("beta_bool", "index/columns/types"),
    ("beta_inf", "finite or missing"),
])
def test_unavailable_or_forged_beta_evidence_never_yields_success(case, reason):
    r, f, betas = _example()
    if case == "bad_dates":
        r = r.iloc[::-1]
    elif case == "dupe_asset":
        r.columns = ["GLD", "GLD"]
    elif case == "bad_factor_clock":
        f.index = f.index + pd.Timedelta(days=30)
    elif case == "bad_factor_text":
        f["LF1"] = f["LF1"].astype(str)
    elif case == "bad_factor_bool":
        f["LF1"] = f["LF1"] > 0
    elif case == "bad_factor_inf":
        f.loc[f.index[1], "LF1"] = np.inf
    elif case == "bad_return_nan":
        r.loc[r.index[1], "GLD"] = np.nan
    elif case == "unknown_beta_asset":
        betas["BAD"] = betas["GLD"]
    elif case == "beta_wrong_dates":
        betas["GLD"] = betas["GLD"].iloc[::-1]
    elif case == "beta_missing_factor":
        betas["GLD"] = betas["GLD"][["LF1"]]
    elif case == "beta_text":
        betas["GLD"]["LF1"] = betas["GLD"]["LF1"].astype(str)
    elif case == "beta_bool":
        betas["GLD"]["LF1"] = betas["GLD"]["LF1"] > 0
    else:
        betas["GLD"].loc[betas["GLD"].index[3], "LF1"] = np.inf
    with pytest.raises(ValueError, match=reason):
        factor_neutral_returns(r, betas, f, n_factors=2)


def test_finite_inputs_with_multiplication_overflow_fail_closed():
    r, f, betas = _example()
    f.loc[f.index[3], "LF1"] = 1e308
    betas["GLD"].loc[betas["GLD"].index[3], "LF1"] = 1e308
    with pytest.raises(ValueError, match="overflowed"):
        factor_neutral_returns(r, betas, f, n_factors=2)


def test_opposite_infinite_products_cannot_be_mistaken_for_warmup_missing():
    r, f, betas = _example()
    f.loc[f.index[3], "LF1"] = 1e308
    f.loc[f.index[3], "LF2"] = -1e308
    betas["GLD"].loc[betas["GLD"].index[3], "LF1"] = 1e308
    betas["GLD"].loc[betas["GLD"].index[3], "LF2"] = 1e308
    # Each multiplier is observed and finite, but common=inf+(-inf)=NaN.
    # This arithmetic failure must be denied, NOT classified as beta warmup.
    with pytest.raises(ValueError, match="overflowed"):
        factor_neutral_returns(r, betas, f, n_factors=2)
