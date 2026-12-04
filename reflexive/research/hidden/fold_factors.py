"""As-of fold projection onto one immutable, train-only PCA basis.

Research-only primitive: caller-supplied UTC-aware return bars are NOT original
first-known provider receipts. This does not independently validate event
maturity, venue sessions, corporate actions, or forecast economics. In
particular LF1 across two independently trained folds is not a stable label.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .pit_factors import FrozenLatentPCA, _validated_returns, fit_frozen_latent_pca

_SCHEMA = "rfa/frozen-fold-projection/1"


@dataclass(frozen=True, slots=True)
class FrozenFoldProjection:
    """Audit-friendly fold split and scores; DataFrames remain research values."""

    schema: str
    decision_asof: pd.Timestamp
    last_label_mature_train_bar: pd.Timestamp
    label_horizon_sessions: int
    model: FrozenLatentPCA
    train_scores: pd.DataFrame
    heldout_scores: pd.DataFrame
    original_source_first_known_attested: bool = False
    broker_execution_allowed: bool = False
    promotion_authorized: bool = False

    @property
    def scores(self) -> pd.DataFrame:
        """Return a fresh assembled score frame, never a view of source input."""
        return pd.concat([self.train_scores, self.heldout_scores]).copy(deep=True)


def fit_frozen_asof_fold(
    observed_returns: pd.DataFrame,
    *,
    decision_asof: pd.Timestamp,
    n_factors: int,
    label_horizon_sessions: int = 5,
) -> FrozenFoldProjection:
    """Fit only on bars with fully matured H-session labels as of decision.

    Source must end **exactly** at decision_asof and be UTC-aware. Train ends
    H observed rows before the decision; all H subsequent rows are projected
    using train parameters, with no re-fit or post-cutoff normalization.

    These are *source-observed* rows, not signed or complete venue sessions.
    The caller MUST attach original provider first-known receipts separately.
    """
    if type(label_horizon_sessions) is not int or label_horizon_sessions not in (1, 5):
        raise ValueError("fold requires explicit 1 or 5 observed-session label horizon")
    if (type(decision_asof) is not pd.Timestamp or pd.isna(decision_asof)
            or decision_asof.tz is None):
        raise ValueError("fold requires explicit timezone-aware decision asof")
    _validated_returns(observed_returns, min_rows=label_horizon_sessions + 3)
    decision_utc = decision_asof.tz_convert("UTC")
    if observed_returns.index[-1].tz_convert("UTC") != decision_utc:
        raise ValueError("fold source must end exactly at decision asof")
    train = observed_returns.iloc[:-label_horizon_sessions]
    future = observed_returns.iloc[-label_horizon_sessions:]
    # A date-local label is mature only when all H later source rows exist.
    model = fit_frozen_latent_pca(
        train, n_factors, decision_asof=train.index[-1]
    )
    # Reuse *exactly* the same frozen parameters in both projections; do not
    # solve SVD again for historical rows or orient signs from heldout data.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        z = (train.to_numpy(dtype=np.float64) - np.asarray(model.means))
        z = z / np.asarray(model.asset_scales)
        values = z @ np.asarray(model.components).T
        values = values / np.asarray(model.factor_scales)
    if not np.isfinite(values).all():
        raise ValueError("fold training score projection overflowed")
    columns = [f"LF{i + 1}" for i in range(n_factors)]
    train_scores = pd.DataFrame(values, index=train.index.copy(), columns=columns)
    heldout_scores = model.transform_future(future)
    if (not train_scores.index.equals(train.index)
            or not heldout_scores.index.equals(future.index)
            or not train_scores.columns.equals(heldout_scores.columns)):
        raise ValueError("fold has incompatible train and heldout score identity")
    return FrozenFoldProjection(
        schema=_SCHEMA,
        decision_asof=decision_utc,
        last_label_mature_train_bar=train.index[-1].tz_convert("UTC"),
        label_horizon_sessions=label_horizon_sessions,
        model=model,
        train_scores=train_scores,
        heldout_scores=heldout_scores,
    )
