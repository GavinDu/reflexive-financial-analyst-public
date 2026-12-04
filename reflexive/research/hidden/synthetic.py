"""Synthetic event generator: kernel-weighted historical events.

E_synthetic = sum_k w_k E_k,  w_k ~ exp(-d(x_now, x_k)^2 / 2 sigma^2)

"What historically happened under conditions most similar to today's?"
Plus the research extension: find CONTRADICTORY events -- similar latent
state, divergent outcomes -- the seed of hidden-factor discovery.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .events import EventRecord


def _state_matrix(events: list[EventRecord]) -> pd.DataFrame:
    m = pd.DataFrame({e.event_id: e.factor_state for e in events}).T
    return m


def state_distances(current_state: pd.Series,
                    events: list[EventRecord]) -> pd.Series:
    """Euclidean distance between today's factor state and each event's."""
    m = _state_matrix(events)
    common = m.columns.intersection(current_state.index)
    if len(common) == 0:
        return pd.Series(np.inf, index=[e.event_id for e in events])
    z = (m[common] - m[common].mean()) / m[common].std().replace(0, np.nan)
    zc = (current_state[common] - m[common].mean()) / \
        m[common].std().replace(0, np.nan)
    d = ((z.fillna(0.0) - zc.fillna(0.0)) ** 2).sum(axis=1) ** 0.5
    return d


def synthetic_event(current_state: pd.Series, events: list[EventRecord],
                    assets: list[str], sigma: float | None = None,
                    horizon: str = "5d",
                    top_k: int | None = None) -> dict:
    """Blend historical response vectors by state similarity.

    Returns weights, the blended response vector, the contributing events,
    and an effective-sample-size diagnostic (low ESS = thin analogy).
    """
    from .events import build_event_matrix
    # The shared matrix owns the supported horizon policy. Reject an
    # unimplemented 21d response even if the supplied event list is empty.
    if horizon not in ("1d", "5d"):
        raise ValueError("unimplemented event response horizon")
    if top_k is not None and (
            type(top_k) is not int or top_k < 1):
        raise ValueError("top_k must be a positive integer")
    d = state_distances(current_state, events)
    d = d.replace([np.inf, -np.inf], np.nan).dropna()
    if d.empty:
        raise ValueError("no events with comparable factor state")
    if sigma is None:
        sigma = float(d.median()) or 1.0
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("invalid synthetic event kernel bandwidth")
    w = np.exp(-(d ** 2) / (2 * sigma ** 2))
    # Confidence values are hypotheses, not automatic authority. Malformed
    # ones must not create negative or nonfinite kernel weights.
    conf = pd.Series({e.event_id: e.confidence for e in events}).reindex(d.index)
    if not np.isfinite(conf.to_numpy(dtype=float)).all() or (
            (conf < 0).any() or (conf > 1).any()):
        raise ValueError("invalid synthetic event confidence")
    w = w * conf
    if top_k is not None:
        keep = w.nlargest(top_k).index
        w = w.loc[keep]
    if not np.isfinite(w.to_numpy()).all() or w.sum() <= 0:
        raise ValueError("no positive finite synthetic event weights")
    w = w / w.sum()
    mat = build_event_matrix([e for e in events if e.event_id in w.index],
                             assets, horizon=horizon)
    # Pandas .sum() skips NaNs, and for an entirely missing asset produces
    # ZERO: an invented observed flat return. Compute each asset's mean
    # using ONLY observed contributors and publish how much kernel weight
    # was actually supported. Coverage is not a calibration guarantee.
    valid = mat.notna() & np.isfinite(mat)
    asset_support = valid.mul(w, axis=0).sum(axis=0)
    numerator = mat.where(valid).mul(w, axis=0).sum(axis=0, min_count=1)
    blended = numerator / asset_support.where(asset_support > 0, np.nan)
    ess = 1.0 / (w ** 2).sum()
    contrib = pd.DataFrame({
        "event_id": w.index,
        "weight": w.values,
        "distance": d.loc[w.index].values,
    }).sort_values("weight", ascending=False).reset_index(drop=True)
    return {"weights": w, "response": blended, "contributors": contrib,
            "asset_response_coverage": asset_support,
            "ess": float(ess), "sigma": float(sigma),
            "horizon": horizon, "broker_execution_allowed": False}


def similar_events(current_state: pd.Series, events: list[EventRecord],
                   n: int = 5) -> pd.DataFrame:
    """Closest historical events by latent-state distance."""
    d = state_distances(current_state, events).nsmallest(n)
    rows = []
    for eid in d.index:
        e = next(e for e in events if e.event_id == eid)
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
