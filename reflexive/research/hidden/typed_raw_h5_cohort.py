"""Historical raw-price H5 density cohort from SOURCE-MATURE typed CAR analogs.

Two non-interchangeable families: event-inclusive *arithmetic residual CAR*
controls historical eligibility/analog weights only; candidate and baseline
KDE data remain decision-exclusive five-session *raw-price* H5 outcomes.
No live/paper PnL, original first-known receipt, fitted KDE or causal alpha.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .joint_h5_eligibility import (
    _CAR,
    _H,
    _PRICE,
    JointMatureH5Events,
    _observed_price_prefix,
)
from .synthetic import TypedSyntheticCAR


@dataclass(frozen=True, slots=True, init=False)
class RawPriceH5KDECohort:
    """Immutable source-matched values. No event CAR numerical responses."""

    density_label_schema: str
    event_eligibility_schema: str
    decision_asof: pd.Timestamp
    baseline_samples: int
    conditional_samples: int
    density_support_ready: bool
    density_support_status: str
    _source_dates: tuple[pd.Timestamp, ...]
    _baseline_returns: tuple[float, ...]
    _conditional_weights: tuple[float, ...]

    @property
    def baseline_h5(self) -> pd.Series:
        return pd.Series(self._baseline_returns,
                         index=pd.DatetimeIndex(self._source_dates), dtype=float)

    @property
    def conditional_h5_weights(self) -> pd.Series:
        return pd.Series(self._conditional_weights,
                         index=pd.DatetimeIndex(self._source_dates), dtype=float)

    @property
    def conditional_mask(self) -> pd.Series:
        return self.conditional_h5_weights > 0

    @property
    def original_source_first_known_attested(self) -> bool:
        return False

    @property
    def broker_execution_allowed(self) -> bool:
        return False

    @property
    def promotion_authorized(self) -> bool:
        return False


def build_typed_raw_h5_kde_cohort(
    joint: JointMatureH5Events, synthetic: TypedSyntheticCAR,
    price_close: pd.DataFrame, assets: list[str], target: str, *,
    decision_asof: pd.Timestamp, min_conditional: int = 30,
    min_baseline: int = 100, baseline_start_at: pd.Timestamp | None = None,
) -> RawPriceH5KDECohort:
    """Reproduce original descriptive 5-row rolling event-date weight map.

    This is only a historical sample builder; the genuine walkforward
    scorer still owns fitted KDE, its realized future H5 and fold auditing.
    A contributor lacking an as-of raw-price label is a *hard error*.
    """
    if (type(joint) is not JointMatureH5Events
            or type(synthetic) is not TypedSyntheticCAR
            or joint.event_response_schema != _CAR
            or joint.density_label_schema != _PRICE
            or synthetic.response_schema != _CAR
            or synthetic.response_origin != "event_inclusive"
            or synthetic.horizon_source_sessions != _H):
        raise ValueError("raw H5 cohort requires disjoint typed CAR and price families")
    if (type(decision_asof) is not pd.Timestamp or pd.isna(decision_asof)
            or decision_asof.tz is None
            or joint.decision_asof != decision_asof
            or synthetic.decision_asof != decision_asof):
        raise ValueError("raw H5 cohort source decision clocks differ")
    if (type(min_conditional) is not int or min_conditional < 1
            or type(min_baseline) is not int or min_baseline < 1):
        raise ValueError("raw H5 cohort needs positive integer density support")
    if (type(assets) is not list or not 1 <= len(assets) <= 256
            or any(type(a) is not str or not a.strip() for a in assets)
            or len(set(assets)) != len(assets) or type(target) is not str
            or target not in assets
            or not isinstance(price_close, pd.DataFrame)
            or not isinstance(price_close.index, pd.DatetimeIndex)
            or price_close.index.tz is None or price_close.index.hasnans
            or not price_close.index.is_unique
            or not price_close.index.is_monotonic_increasing
            or not price_close.columns.equals(pd.Index(assets))
            or len(price_close) * len(assets) > 1000000):
        raise ValueError("raw H5 cohort requires aligned EOD price/asset source")
    observed = int(price_close.index.get_indexer([decision_asof])[0])
    if observed < _H:
        raise ValueError("raw H5 cohort decision requires complete past price labels")
    source = price_close.index[:observed + 1]
    if not source.tz_convert("UTC").normalize().is_unique:
        # A source-EOD duplicate on/before the decision is never a second
        # H5 observation. Future day duplicates cannot rewrite past replay.
        raise ValueError("raw H5 cohort source has repeated observed UTC day")
    measured = _observed_price_prefix(price_close, observed)
    target_px = measured[:, assets.index(target)]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        gross = target_px[_H:] / target_px[:-_H]
        values = gross - 1.0
    if (not np.isfinite(gross).all() or (gross <= 0).any()
            or not np.isfinite(values).all() or (values <= -1).any()):
        raise ValueError("raw H5 cohort source return overflow or false -100% underflow")
    dates = source[:-_H]
    if baseline_start_at is not None:
        if (type(baseline_start_at) is not pd.Timestamp
                or pd.isna(baseline_start_at) or baseline_start_at.tz is None):
            raise ValueError("raw H5 beta-ready source boundary requires exact aware start")
        baseline_pos = int(dates.get_indexer([baseline_start_at])[0])
        if baseline_pos < 0:
            raise ValueError("raw H5 beta-ready start not on mature source label grid")
        # Candidate and baseline label dates must have the same preregistered
        # beta-available start, rather than comparing later selected analogs
        # with early raw-price windows whose latent CAR was unknowable.
        dates = dates[baseline_pos:]
        values = values[baseline_pos:]
    datepos = {at: i for i, at in enumerate(dates)}
    if (len(joint.event_ids) != len(joint.car_source_ends)
            or len(joint.event_ids) != len(joint.price_label_exits)
            or len(set(joint.event_ids)) != len(joint.event_ids)):
        raise ValueError("raw H5 cohort has malformed joint event identities/clocks")
    joint_events = joint.event_records
    if len(joint_events) != len(joint.event_ids):
        raise ValueError("raw H5 cohort joint event record identity mismatch")
    event_map = {}
    for i, event in enumerate(joint_events):
        eid = joint.event_ids[i]
        if event.event_id != eid or event.event_car_family != _CAR:
            raise ValueError("raw H5 cohort requires a source-typed CAR event")
        entry = int(price_close.index.get_indexer([event.date])[0])
        if (entry < 1 or entry + _H > observed
                or price_close.index[entry + _H] != joint.price_label_exits[i]
                or price_close.index[entry + _H - 1] != joint.car_source_ends[i]):
            raise ValueError("raw H5 cohort source event/price H5 exit clocks mismatch")
        if event.date not in datepos:
            raise ValueError("raw H5 contributor has no fully source-mature price label")
        event_map[eid] = event.date

    contributors = synthetic.contributors
    weights = synthetic.weights
    if (not isinstance(contributors, pd.DataFrame)
            or list(contributors.columns) != ["event_id", "weight", "distance"]
            or not isinstance(weights, pd.Series) or weights.empty
            or not weights.index.is_unique
            or list(weights.index) != list(contributors["event_id"])
            or getattr(contributors["weight"].dtype, "kind", "") not in "iuf"
            or getattr(contributors["distance"].dtype, "kind", "") not in "iuf"):
        raise ValueError("raw H5 cohort has incompatible typed analog contributors")
    amounts = weights.to_numpy(dtype=float)
    reported = contributors["weight"].to_numpy(dtype=float)
    distances = contributors["distance"].to_numpy(dtype=float)
    if (len(amounts) < 2 or not np.isfinite(amounts).all()
            or not (amounts > 0).all() or not np.isfinite(reported).all()
            or not np.array_equal(amounts, reported)
            or not np.isfinite(distances).all() or (distances < 0).any()
            or not np.isclose(amounts.sum(), 1.0, rtol=0, atol=1e-12)
            or any(type(eid) is not str or eid not in event_map for eid in weights.index)):
        raise ValueError("raw H5 cohort has unmeasured/forged analog contributions")
    # Sum event weights on the *entry-date* raw H5 grid, and roll 5 bars
    # exactly as in the original scorer. No source CAR magnitude is read.
    anchor = np.zeros(len(dates), dtype=float)
    for eid, weight in zip(weights.index, amounts):
        anchor[datepos[event_map[eid]]] += weight
    if not np.isfinite(anchor).all():
        raise ValueError("raw H5 contributor source weights are nonfinite")
    spread = pd.Series(anchor).rolling(_H, min_periods=1).mean().to_numpy(dtype=float)
    if not np.isfinite(spread).all() or (spread < 0).any():
        raise ValueError("raw H5 contributor rolling weights are invalid")
    n_cond = int((spread > 0).sum())
    n_base = len(values)
    ready = n_cond >= min_conditional and n_base >= min_baseline
    result = object.__new__(RawPriceH5KDECohort)
    for field, value in (
            ("density_label_schema", _PRICE),
            ("event_eligibility_schema", _CAR),
            ("decision_asof", decision_asof),
            ("baseline_samples", n_base),
            ("conditional_samples", n_cond),
            ("density_support_ready", ready),
            ("density_support_status", "MODELED_SOURCE_SUPPORT_ONLY" if ready
             else "INCONCLUSIVE_INSUFFICIENT_H5_SOURCE_SUPPORT"),
            ("_source_dates", tuple(dates)),
            ("_baseline_returns", tuple(float(v) for v in values)),
            ("_conditional_weights", tuple(float(w) for w in spread))):
        object.__setattr__(result, field, value)
    return result
