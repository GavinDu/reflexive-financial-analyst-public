"""Synthetic event generator: kernel-weighted historical events.

E_synthetic = sum_k w_k E_k,  w_k ~ exp(-d(x_now, x_k)^2 / 2 sigma^2)

"What historically happened under conditions most similar to today's?"
Plus the research extension: find CONTRADICTORY events -- similar latent
state, divergent outcomes -- the seed of hidden-factor discovery.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd

from .events import EventRecord
from .state_distance import _numeric_state, state_distances


def _state_matrix(events: list[EventRecord]) -> pd.DataFrame:
    """Positive-confidence state matrix for descriptive hidden-factor clustering."""
    eligible = []
    for event in events:
        if _strict_event_confidence(event) > 0:
            eligible.append(event)
    return pd.DataFrame({event.event_id: event.factor_state for event in eligible}).T


def _strict_event_confidence(event: object) -> float:
    """Validate untrusted event provenance weight BEFORE state omission.

    An unidentifiable factor vector can be a legitimate source-missing event,
    but may not conceal a malformed/forged confidence payload. Do not coerce
    Boolean, NumPy scalar, text, NaN, infinity or an out-of-range value.
    """
    value = getattr(event, "confidence", None)
    if (type(value) not in (int, float) or not 0 <= value <= 1
            or not isfinite(value)):
        raise ValueError("invalid synthetic event confidence")
    return float(value)


@dataclass(frozen=True, slots=True, init=False)
class TypedSyntheticCAR:
    """Immutable, explicitly NONTRADABLE synthetic event-CAR research result.

    No generic ".response" attribute: callers must choose the additive CAR
    unit deliberately instead of confusing it with a gross/raw-price H5 PnL.
    """

    response_schema: str
    response_origin: str
    horizon_source_sessions: int
    decision_asof: pd.Timestamp
    ess: float
    sigma: float
    _assets: tuple[str, ...]
    _values: tuple[float, ...]
    _event_ids: tuple[str, ...]
    _weights: tuple[float, ...]
    _distances: tuple[float, ...]

    @property
    def arithmetic_event_car(self) -> pd.Series:
        return pd.Series(self._values, index=pd.Index(self._assets), dtype=float)

    @property
    def weights(self) -> pd.Series:
        return pd.Series(self._weights, index=pd.Index(self._event_ids), dtype=float)

    @property
    def contributors(self) -> pd.DataFrame:
        return pd.DataFrame({"event_id": self._event_ids,
                             "weight": self._weights,
                             "distance": self._distances})

    @property
    def source_first_known_attested(self) -> bool:
        return False

    @property
    def broker_execution_allowed(self) -> bool:
        return False

    @property
    def promotion_authorized(self) -> bool:
        return False


def synthetic_event(current_state: pd.Series, events: list[EventRecord],
                    assets: list[str], sigma: float | None = None,
                    horizon: str = "5d",
                    top_k: int | None = None, *,
                    response_family: str = "legacy",
                    source_sessions: pd.DatetimeIndex | None = None,
                    decision_asof: pd.Timestamp | None = None,
                    ) -> dict | TypedSyntheticCAR:
    """Blend historical response vectors by state similarity.

    Returns weights, the blended response vector, the contributing events,
    and an effective-sample-size diagnostic (low ESS = thin analogy).
    """
    from .events import build_event_matrix
    if type(response_family) is not str or response_family not in ("legacy", "typed_car_h5"):
        raise ValueError("synthetic analog requires explicit supported response family")
    if response_family == "legacy" and (
            source_sessions is not None or decision_asof is not None):
        raise ValueError("legacy synthetic response cannot claim typed source-clock context")
    if response_family == "typed_car_h5" and horizon != "5d":
        raise ValueError("typed synthetic CAR requires five event-inclusive sessions")
    if (horizon not in ("1d", "5d") or not isinstance(assets, list)
            or not assets
            or any(type(a) is not str or not a.strip() for a in assets)
            or len(set(assets)) != len(assets)):
        raise ValueError("hidden synthetic event requires explicit asset/horizon contract")
    if (sigma is not None and (
            isinstance(sigma, bool) or type(sigma) not in (int, float)
            or not np.isfinite(sigma) or sigma <= 0)):
        raise ValueError("invalid synthetic analog kernel bandwidth")
    if top_k is not None and (type(top_k) is not int or top_k < 1):
        raise ValueError("invalid synthetic analog contributing event count")
    if type(events) is not list or not 1 <= len(events) <= 10000:
        raise ValueError("synthetic analog requires bounded historical events")
    # Validate the event identity envelope before any evidence filtering.
    if (any(not isinstance(e, EventRecord) for e in events)
            or any(type(e.event_id) is not str or not e.event_id.strip()
                   for e in events)
            or len({e.event_id for e in events}) != len(events)):
        raise ValueError("invalid or duplicate synthetic historical event identity")
    # Validate *all* confidence payloads first, including records with missing
    # factor state. A malformed source weight cannot hide behind comparability.
    confidences = {e.event_id: _strict_event_confidence(e) for e in events}
    # A nominally ZERO-confidence event must not set the historical center,
    # factor scales or automatic kernel bandwidth of *positive* contributors.
    # Exclude it before distance fitting, not just from final exposure.
    if (not isinstance(current_state, pd.Series) or current_state.empty
            or not current_state.index.is_unique
            or any(type(k) is not str or not k.strip()
                   for k in current_state.index)):
        raise ValueError("synthetic analog requires named current factors")
    if _numeric_state(current_state, list(current_state.index)) is None:
        raise ValueError("synthetic analog current state is not fully observed")
    eligible = []
    for e in events:
        if _numeric_state(getattr(e, "factor_state", None), list(current_state.index)) is None:
            # Preserve #249: an unidentified state is not comparable evidence.
            continue
        if confidences[e.event_id] > 0:
            eligible.append(e)
    if not eligible:
        raise ValueError("synthetic analog lacks positive finite event weights")
    if response_family == "typed_car_h5" and len(eligible) < 2:
        raise ValueError("typed synthetic CAR needs two positive identifiable analog states")
    typed_matrix = None
    if response_family == "typed_car_h5":
        from .typed_car_matrix import build_source_mature_car_h5
        # Zero-confidence and incomparable events are not evidence in the
        # typed response cohort; they cannot poison a positive analog's CAR.
        typed_matrix = build_source_mature_car_h5(
            eligible, assets, source_sessions, decision_asof=decision_asof)
    if len(eligible) == 1:
        # Backward-compatible, explicitly descriptive single-example direct API:
        # there is no population scale to estimate. The full MVP independently
        # requires >=2 comparables before declaring any synthetic scenario.
        d = pd.Series({eligible[0].event_id: 0.0}, dtype=float)
    else:
        d = state_distances(current_state, eligible)
        d = d.replace([np.inf, -np.inf], np.nan).dropna()
    if d.empty:
        raise ValueError("no events with comparable factor state")
    if sigma is None:
        sigma = float(d.median()) or 1.0
    w = np.exp(-(d ** 2) / (2 * sigma ** 2))
    confidence = pd.Series({e.event_id: float(e.confidence) for e in eligible}, dtype=float)
    w = w * confidence.reindex(w.index)
    w = w.loc[(w > 0) & np.isfinite(w)]
    if top_k is not None:
        w = w.nlargest(top_k)
    total_weight = float(w.sum())
    if not isfinite(total_weight) or total_weight <= 0:
        raise ValueError("synthetic analog lacks positive finite event weights")
    if response_family == "typed_car_h5" and len(w) < 2:
        raise ValueError("typed synthetic CAR needs two positive final contributors")
    w = w / total_weight
    if typed_matrix is None:
        mat = build_event_matrix([e for e in events if e.event_id in w.index],
                                 assets, horizon=horizon).reindex(w.index)
    else:
        mat = typed_matrix.data.reindex(w.index)
    if (mat.empty or not mat.columns.equals(pd.Index(assets))
            or any(getattr(t, "kind", "") not in "iuf" for t in mat.dtypes)
            or not np.isfinite(mat.to_numpy(dtype=float)).all()):
        # Pandas .sum(skipna=True) otherwise fabricates a 0% response
        # for a missing asset, including when ALL contributing data are NaN.
        raise ValueError("incomplete historical event/asset response")
    blended = mat.mul(w, axis=0).sum(axis=0, skipna=False)
    if not np.isfinite(blended.to_numpy(dtype=float)).all():
        raise ValueError("nonfinite synthetic historical response")
    ess = 1.0 / (w ** 2).sum()
    contrib = pd.DataFrame({
        "event_id": w.index,
        "weight": w.values,
        "distance": d.loc[w.index].values,
    }).sort_values("weight", ascending=False).reset_index(drop=True)
    if typed_matrix is not None:
        result = object.__new__(TypedSyntheticCAR)
        for field, value in (
                ("response_schema", typed_matrix.response_schema),
                ("response_origin", typed_matrix.response_origin),
                ("horizon_source_sessions", typed_matrix.horizon_source_sessions),
                ("decision_asof", typed_matrix.decision_asof),
                ("ess", float(ess)),
                ("sigma", float(sigma)),
                ("_assets", tuple(assets)),
                ("_values", tuple(float(x) for x in blended.to_numpy(dtype=float))),
                ("_event_ids", tuple(contrib["event_id"])),
                ("_weights", tuple(float(x) for x in contrib["weight"])),
                ("_distances", tuple(float(x) for x in contrib["distance"]))):
            object.__setattr__(result, field, value)
        return result
    return {"weights": w, "response": blended, "contributors": contrib,
            "ess": float(ess), "sigma": float(sigma),
            "horizon": horizon}


def similar_events(current_state: pd.Series, events: list[EventRecord],
                   n: int = 5) -> pd.DataFrame:
    """Closest historical events by latent-state distance."""
    if not isinstance(events, (list, tuple)) or not 1 <= len(events) <= 10000:
        raise ValueError("synthetic analog requires bounded historical events")
    eligible = []
    for event in events:
        confidence = _strict_event_confidence(event)
        if confidence > 0:
            eligible.append(event)
    if len(eligible) < 2:
        raise ValueError("synthetic analog lacks two positive-confidence event states")
    d = state_distances(current_state, eligible)
    d = d.replace([np.inf, -np.inf], np.nan).dropna().nsmallest(n)
    rows = []
    for eid in d.index:
        e = next(e for e in eligible if e.event_id == eid)
        rows.append({"event_id": eid, "date": e.date, "label": e.label,
                     "event_type": e.event_type, "distance": float(d[eid]),
                     "confidence": e.confidence})
    return pd.DataFrame(rows)


def contradictory_events(current_state: pd.Series, events: list[EventRecord],
                         target: str, n: int = 5,
                         horizon: str = "5d") -> pd.DataFrame:
    """Similar state, DIVERGENT outcomes on the target asset.

    The dispersion inside this set is the scent of a hidden factor:
    same measured state, different market response -> something unmeasured
    mattered. See hidden.py for the follow-up.
    """
    from .events import build_event_matrix
    sim = similar_events(current_state, events, n=max(n * 3, 10))
    ids = sim["event_id"].tolist()
    evs = [e for e in events if e.event_id in ids]
    mat = build_event_matrix(evs, [target], horizon=horizon)
    out = sim[sim["event_id"].isin(mat.index)].copy()
    out["target_response"] = out["event_id"].map(mat[target])
    out = out.dropna(subset=["target_response"])
    out["deviation"] = (out["target_response"] - out["target_response"].mean()
                        ).abs()
    return out.sort_values("deviation", ascending=False
                           ).head(n).reset_index(drop=True)
