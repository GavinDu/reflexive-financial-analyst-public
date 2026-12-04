"""#215: no invented latent factor from a rank-deficient source matrix."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.factors import extract_latent_factors


def _source():
    idx = pd.bdate_range("2024-01-02", periods=160)
    k = np.arange(len(idx), dtype=float)
    return pd.DataFrame({
        "GLD": np.sin(k / 5) + .1 * np.cos(k / 11),
        "VOO": np.cos(k / 7) + .2 * np.sin(k / 13),
        "TLT": np.sin(k / 17) - .25 * np.cos(k / 29),
    }, index=idx)


def test_finite_identifiable_three_factors_and_source_immutability():
    data = _source()
    before = deepcopy(data)
    factors, loadings, explained = extract_latent_factors(data, n_factors=3)
    assert factors.shape == (len(data), 3)
    assert loadings.shape == (3, 3)
    assert list(factors.columns) == ["LF1", "LF2", "LF3"]
    assert np.isfinite(factors.to_numpy()).all()
    assert np.isfinite(loadings.to_numpy()).all()
    assert np.isfinite(explained.to_numpy()).all()
    assert explained.sum() <= 1 + 1e-9
    np.testing.assert_allclose(factors.std(ddof=0).to_numpy(),
                               np.ones(3), atol=1e-8)
    pd.testing.assert_frame_equal(data, before)


@pytest.mark.parametrize("case,reason", [
    ("all_zero", "constant or unscaled"),
    ("constant_one", "constant or unscaled"),
    ("identical_two", "rank deficient"),
    ("near_identical", "rank deficient"),
    ("nan", "nonfinite returns"),
    ("inf", "nonfinite returns"),
    ("string", "typed numeric"),
    ("boolean", "typed numeric"),
    ("reversed", "complete ordered dated"),
    ("duplicate_date", "complete ordered dated"),
    ("duplicate_symbol", "complete ordered dated"),
    ("too_short", "complete ordered dated"),
])
def test_nonidentifiable_or_malformed_observations_never_emit_nan_factors(case, reason):
    matrix = _source()
    count = 2
    if case == "all_zero":
        matrix.loc[:, :] = 0.0
    elif case == "constant_one":
        matrix["TLT"] = 0.0
    elif case == "identical_two":
        matrix = matrix[["GLD", "VOO"]].copy()
        matrix["VOO"] = matrix["GLD"]
    elif case == "near_identical":
        matrix = matrix[["GLD", "VOO"]].copy()
        noise = np.cos(np.arange(len(matrix), dtype=float) / 7)
        matrix["VOO"] = matrix["GLD"] + 1e-12 * noise
    elif case == "nan":
        matrix.iloc[70, 0] = np.nan
    elif case == "inf":
        matrix.iloc[70, 0] = np.inf
    elif case == "string":
        matrix["GLD"] = matrix["GLD"].astype(str)
    elif case == "boolean":
        matrix["GLD"] = matrix["GLD"] > 0
    elif case == "reversed":
        matrix = matrix.iloc[::-1]
    elif case == "duplicate_date":
        matrix.index = pd.DatetimeIndex(
            [matrix.index[0]] * len(matrix))
    elif case == "duplicate_symbol":
        matrix.columns = ["GLD", "GLD", "TLT"]
    else:
        matrix = matrix.iloc[:2]
    with pytest.raises(ValueError, match=reason):
        extract_latent_factors(matrix, n_factors=count)


@pytest.mark.parametrize("bad", [0, -1, 4, True, False, 2.0, "2", None])
def test_untyped_or_oversized_requested_factor_count_rejected(bad):
    with pytest.raises(ValueError, match="explicitly supported factor count"):
        extract_latent_factors(_source(), n_factors=bad)


def test_legitimate_single_retained_factor_does_not_require_full_rank():
    data = _source()[["GLD", "VOO"]]
    data["VOO"] = data["GLD"]
    factors, loadings, explained = extract_latent_factors(data, n_factors=1)
    assert factors.shape == (len(data), 1)
    assert loadings.shape == (2, 1)
    assert np.isfinite(explained.iloc[0])
    # Two identical assets only support one independent mathematical factor.
