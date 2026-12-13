"""Independent covariance-eigenproblem check for locally audited frozen PCA.

This validates the source-fitted *mathematical* PCA basis, not external first-known
market provenance, crossfold stable factor labels, or production execution.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def verify_frozen_pca_optimality(train_returns: pd.DataFrame, model: object) -> None:
    """Fail if purported frozen PCA parameters are not the source's leading PCs.

    This independent covariance eigen-decomposition complements source/SHA and
    projection-identity verification. It deliberately does not refit or replace
    the model used in the original scorer.
    """
    if (not isinstance(train_returns, pd.DataFrame) or len(train_returns) < 3
            or not isinstance(train_returns.index, pd.DatetimeIndex)
            or train_returns.index.tz is None or train_returns.index.hasnans
            or not train_returns.index.is_unique
            or not train_returns.index.is_monotonic_increasing
            or not train_returns.columns.is_unique
            or any(type(a) is not str or not a.strip() for a in train_returns.columns)
            or any(getattr(dtype, "kind", "") not in "iuf" for dtype in train_returns.dtypes)):
        raise ValueError("frozen audit requires ordered numeric source returns")
    try:
        observed = train_returns.to_numpy(dtype=np.float64)
        means = np.asarray(model.means, dtype=np.float64)
        scales = np.asarray(model.asset_scales, dtype=np.float64)
        components = np.asarray(model.components, dtype=np.float64)
        factor_scales = np.asarray(model.factor_scales, dtype=np.float64)
        variance = np.asarray(model.explained_variance, dtype=np.float64)
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("frozen PCA audit requires numeric model parameters") from exc
    n, p = observed.shape
    if components.ndim != 2:
        raise ValueError("frozen PCA audit requires a K by assets loading basis")
    k = components.shape[0]
    if (not 1 <= p <= 256 or not 1 <= k <= min(n - 1, p)
            or n * p > 2_000_000
            or components.shape != (k, p)
            or means.shape != (p,) or scales.shape != (p,)
            or factor_scales.shape != (k,) or variance.shape != (k,)
            or not np.isfinite(observed).all()
            or not np.isfinite(means).all()
            or not np.isfinite(scales).all()
            or not np.isfinite(components).all()
            or not np.isfinite(factor_scales).all()
            or not np.isfinite(variance).all()
            or (scales <= 0).any() or (factor_scales <= 0).any()):
        raise ValueError("frozen PCA audit requires finite identifiable model dimensions")

    # Recompute the population used by canonical PCA independently, then
    # compute covariance eigenvalues rather than trusting the fit's SVD.
    measured_means = observed.mean(axis=0)
    measured_scales = observed.std(axis=0, ddof=1)
    if (not np.isfinite(measured_means).all()
            or not np.isfinite(measured_scales).all()
            or (measured_scales <= 0).any()
            or not np.allclose(means, measured_means, rtol=1e-10, atol=1e-12)
            or not np.allclose(scales, measured_scales, rtol=1e-10, atol=1e-12)):
        raise ValueError("frozen PCA audit means or asset scales do not match training source")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        z = (observed - measured_means) / measured_scales
        covariance = z.T @ z / (n - 1)
    if not np.isfinite(z).all() or not np.isfinite(covariance).all():
        raise ValueError("frozen PCA audit standardized covariance overflowed")
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    except np.linalg.LinAlgError as exc:
        raise ValueError("frozen PCA audit eigen-decomposition failed") from exc
    eigenvalues = eigenvalues[::-1]
    eigenvectors = eigenvectors[:, ::-1]
    leading = eigenvalues[:k]
    if (not np.isfinite(eigenvalues).all() or leading[-1] <= 0
            or leading[-1] <= 1e-16 * eigenvalues[0]
            or not np.isfinite(eigenvalues.sum())
            or eigenvalues.sum() <= 0):
        raise ValueError("frozen PCA audit has unidentifiable leading eigenvalues")

    # Strictly resolve the retained eigenspaces, including the cut at K+1.
    # SVD also refuses non-unique leading vectors; a degenerate space has no
    # canonical factor identity even if the projected returns happen to fit.
    # Source SVD rejects gaps <= 1e-8 of the top singular value.
    # Eigenvalue gaps scale as (s_i+s_j)*delta_s, at most 2*s0*delta_s.
    tolerance = 2e-8 * eigenvalues[0]
    if (k > 1 and np.any(np.abs(np.diff(leading)) <= tolerance)) or (
        k < p and abs(eigenvalues[k - 1] - eigenvalues[k]) <= tolerance
    ):
        raise ValueError("frozen PCA audit eigenbasis is not identifiable")

    # Orthonormality + leading eigenvectors + anchored sign guarantee the
    # claimed source basis cannot be a rotated lower-variance alternative.
    gram = components @ components.T
    if not np.allclose(gram, np.eye(k), atol=1e-8, rtol=0):
        raise ValueError("frozen PCA audit components are not orthonormal")
    for i, row in enumerate(components):
        pivot = int(np.argmax(np.abs(row)))
        if row[pivot] < 0:
            raise ValueError("frozen PCA audit factor sign anchor is not canonical")
        expected = eigenvectors[:, i]
        if expected[pivot] < 0:
            expected = -expected
        # Use an explicit finite tolerance above float64 eigensolver epsilon;
        # very close principal directions should fail closed, not be approved.
        if not np.allclose(row, expected, rtol=0, atol=1e-6):
            raise ValueError("frozen PCA audit loadings are not leading source eigenvectors")

    scores = z @ components.T
    measured_factor_scales = scores.std(axis=0, ddof=0)
    explained = leading / eigenvalues.sum()
    if (not np.isfinite(measured_factor_scales).all()
            or (measured_factor_scales <= 0).any()
            or not np.allclose(factor_scales, measured_factor_scales,
                               rtol=1e-8, atol=1e-10)
            or not np.allclose(variance, explained,
                               rtol=1e-8, atol=1e-10)):
        raise ValueError("frozen PCA audit factor scales or variance are not source optimal")
