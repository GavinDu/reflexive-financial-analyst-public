"""Frozen train-only latent factor basis for research-only OOS experiments.

This module cannot attest original provider first-known clocks, market execution
or predictive alpha. Every transform uses *only* train-fold means, scales,
loadings, factor scales and sign orientation. It never refits on held-out data.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import pandas as pd

_SCHEMA = "rfa/frozen-latent-pca/1"
_MAX_ASSETS = 256
_MAX_CELLS = 2_000_000
_MIN_SESSIONS = 3
_RANK_REL_TOL = 1e-8


def _validated_returns(frame: pd.DataFrame, *, min_rows: int) -> np.ndarray:
    """Strict finite, bounded, UTC-instant input; no coercion or zero fill."""
    if (not isinstance(frame, pd.DataFrame)
            or frame.shape[0] < min_rows
            or not 1 <= frame.shape[1] <= _MAX_ASSETS
            or frame.shape[0] * frame.shape[1] > _MAX_CELLS
            or not isinstance(frame.index, pd.DatetimeIndex)
            or frame.index.tz is None or frame.index.hasnans
            or not frame.index.is_unique
            or not frame.index.is_monotonic_increasing
            or not frame.columns.is_unique
            or any(type(c) is not str or not c.strip() for c in frame.columns)
            or any(getattr(dt, "kind", None) not in "iuf" for dt in frame.dtypes)):
        raise ValueError("frozen PCA requires finite typed UTC-aware source returns")
    # H1/H5 maturity counts *daily source sessions*, not intraday bars.
    # A different timestamp on the same UTC date is not a new EOD session.
    # Check the supplied rows before computing covariance or score geometry.
    if not frame.index.tz_convert("UTC").normalize().is_unique:
        raise ValueError("frozen PCA requires one observed source session per UTC day")
    try:
        array = frame.to_numpy(dtype=np.float64)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("frozen PCA numeric input cannot be represented") from exc
    if not np.isfinite(array).all():
        raise ValueError("frozen PCA requires complete finite observations")
    # A typed integer source must not be silently altered by conversion to
    # binary64. In particular distinct 2**53+1 / 2**53 marks can become
    # identical, falsifying the covariance, model digest and heldout state.
    # Check actual loss rather than banning exactly representable large ints.
    for col, dtype in enumerate(frame.dtypes):
        if getattr(dtype, "kind", "") in "iu":
            source = frame.iloc[:, col].to_numpy()
            if any(int(measured) != int(original)
                   for original, measured in zip(source, array[:, col], strict=True)):
                raise ValueError("frozen PCA integer return loses precision as float")
    return array


def _aware_utc(value: pd.Timestamp) -> pd.Timestamp:
    if not isinstance(value, pd.Timestamp) or value.tz is None or pd.isna(value):
        raise ValueError("frozen PCA needs an explicit aware decision cutoff")
    return value.tz_convert("UTC")


@dataclass(frozen=True, slots=True)
class FrozenLatentPCA:
    """Immutable train-fold parameters, NOT a calibrated or tradable model."""
    schema: str
    training_cutoff: pd.Timestamp
    last_train_bar: pd.Timestamp
    assets: tuple[str, ...]
    means: tuple[float, ...]
    asset_scales: tuple[float, ...]
    components: tuple[tuple[float, ...], ...]
    factor_scales: tuple[float, ...]
    explained_variance: tuple[float, ...]
    training_digest_sha256: str
    n_train_sessions: int
    source_first_known_attested: bool = False
    broker_execution_allowed: bool = False

    def transform_future(self, future_returns: pd.DataFrame) -> pd.DataFrame:
        """Map future rows into the *frozen* train basis, never fit on them."""
        values = _validated_returns(future_returns, min_rows=1)
        if tuple(future_returns.columns) != self.assets:
            raise ValueError("frozen PCA heldout asset order differs from fitted basis")
        stamps = future_returns.index.tz_convert("UTC")
        if (stamps[0] <= self.training_cutoff
                or stamps[0].normalize() <= self.training_cutoff.normalize()):
            raise ValueError("frozen PCA heldout source day must follow training session")
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            z = (values - np.asarray(self.means)) / np.asarray(self.asset_scales)
            scores = z @ np.asarray(self.components).T
            scores = scores / np.asarray(self.factor_scales)
        if not np.isfinite(scores).all():
            raise ValueError("frozen PCA heldout transform overflowed")
        names = [f"LF{i + 1}" for i in range(len(self.components))]
        return pd.DataFrame(scores, index=future_returns.index.copy(), columns=names)


def fit_frozen_latent_pca(
    train_returns: pd.DataFrame,
    n_factors: int,
    *,
    decision_asof: pd.Timestamp,
) -> FrozenLatentPCA:
    """Fit one fold's PCA on train data available no later than decision_asof.

    A local return bar date is not independent proof of original source
    availability. Source receipts and purged label maturities are separate.
    """
    if type(n_factors) is not int:
        raise ValueError("frozen PCA needs an explicit integer factor count")
    values = _validated_returns(train_returns, min_rows=_MIN_SESSIONS)
    n, p = values.shape
    if not 1 <= n_factors <= min(n - 1, p):
        raise ValueError("frozen PCA factor count exceeds identifiable dimensions")
    cutoff = _aware_utc(decision_asof)
    end = train_returns.index[-1].tz_convert("UTC")
    if end > cutoff:
        raise ValueError("frozen PCA training bar is later than decision cutoff")
    means = values.mean(axis=0)
    scales = values.std(axis=0, ddof=1)
    if (not np.isfinite(means).all() or not np.isfinite(scales).all()
            or (scales <= 0).any()):
        raise ValueError("frozen PCA cannot identify constant assets")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        z = (values - means) / scales
    if not np.isfinite(z).all():
        raise ValueError("frozen PCA standardized train returns overflowed")
    try:
        _, s, vt = np.linalg.svd(z, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError("frozen PCA training SVD failed") from exc
    if (not np.isfinite(s).all() or s[0] <= 0
            or s[n_factors - 1] <= _RANK_REL_TOL * s[0]):
        raise ValueError("frozen PCA chosen basis is rank deficient")
    # Singular vectors are not uniquely identified when eigenvalues tie:
    # sign anchoring alone cannot stabilize a freely rotating factor basis.
    # Include the selection boundary (k versus k+1) as well as internal ties.
    relevant_gaps = np.diff(s[:min(len(s), n_factors + 1)])
    if (relevant_gaps.size
            and (np.abs(relevant_gaps) <= _RANK_REL_TOL * s[0]).any()):
        raise ValueError("frozen PCA basis orientation is not identifiable")
    components = vt[:n_factors].copy()
    # SVD has arbitrary sign: anchor each factor's largest-absolute loading
    # positive so repeat fits on exactly the same inputs have stable semantics.
    for row in components:
        pivot = int(np.argmax(np.abs(row)))
        if row[pivot] < 0:
            row *= -1
    with np.errstate(over="ignore", invalid="ignore"):
        scores = z @ components.T
    factors_std = scores.std(axis=0, ddof=0)
    if not np.isfinite(factors_std).all() or (factors_std <= 0).any():
        raise ValueError("frozen PCA training factor scale is unidentifiable")
    explained = np.square(s[:n_factors]) / np.square(s).sum()
    if not np.isfinite(explained).all():
        raise ValueError("frozen PCA explained variance is not finite")
    header = json.dumps({"schema": _SCHEMA, "assets": list(train_returns.columns),
                         "cutoff": cutoff.isoformat(),
                         "sessions": train_returns.index.tz_convert("UTC").as_unit("ns").asi8.tolist(),
                         "n_factors": n_factors}, sort_keys=True, separators=(",", ":"))
    canonical = np.ascontiguousarray(values.astype("<f8", copy=False)).tobytes()
    digest = sha256(header.encode("utf-8") + b"\x00" + canonical).hexdigest()
    return FrozenLatentPCA(
        schema=_SCHEMA,
        training_cutoff=cutoff,
        last_train_bar=end,
        assets=tuple(train_returns.columns),
        means=tuple(map(float, means)),
        asset_scales=tuple(map(float, scales)),
        components=tuple(tuple(map(float, row)) for row in components),
        factor_scales=tuple(map(float, factors_std)),
        explained_variance=tuple(map(float, explained)),
        training_digest_sha256=digest,
        n_train_sessions=n,
    )
