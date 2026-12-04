"""Compose rank-validated PCA with unavailable rolling-beta residual handling."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd

from reflexive.research.hidden.factors import (
    estimate_betas,
    extract_latent_factors,
    factor_neutral_returns,
)


def test_independently_identifiable_pca_and_trailing_beta_warmup():
    rng = np.random.default_rng(219215)
    days = pd.bdate_range("2024-01-02", periods=176)
    source = pd.DataFrame(
        {"GLD": rng.normal(0.0, 0.015, len(days)),
         "VOO": rng.normal(0.0, 0.01, len(days)),
         "TLT": rng.normal(0.0, 0.012, len(days))},
        index=days,
    )
    original = deepcopy(source)
    factors, loadings, explained = extract_latent_factors(source, n_factors=2)
    assert list(factors.columns) == ["LF1", "LF2"]
    assert loadings.shape == (3, 2)
    assert explained.gt(0).all() and np.isfinite(factors.to_numpy()).all()
    betas = estimate_betas(source, factors, window=126, step=21, min_periods=63)
    residual = factor_neutral_returns(source, betas, factors, n_factors=2)
    assert residual.iloc[:126].isna().all().all()
    assert np.isfinite(residual.iloc[126:].to_numpy()).all()
    pd.testing.assert_frame_equal(source, original)
    assert not np.allclose(residual.iloc[126:].to_numpy(), source.iloc[126:].to_numpy())
