"""Synthetic event generator: kernel-weighted historical events.

E_synthetic = sum_k w_k E_k,  w_k ~ exp(-d(x_now, x_k)^2 / 2 sigma^2)

"What historically happened under conditions most similar to today's?"
Plus the research extension: find CONTRADICTORY events -- similar latent
state, divergent outcomes -- the seed of hidden-factor discovery.
"""
from __future__ import annotations

from math import isfinite

import numpy as np
import pandas as pd

from .events import EventRecord
from .state_distance import state_distances, _numeric_state


def synthetic_event(current_state: pd.Series, events: list[EventRecord],
                    assets: list[str], sigma: float | None = None,
                    horizon: str = "5d",
                    top_k: int | None = None) -> dict:
    """Blend historical response vectors by state similarity.

    Returns weights, the blended response vector, the contributing events,
    and an effective-sample-size diagnostic (low ESS = thin analogy).
    """
    from .events import build_event_matrix
    if (horizon not in ("1d", "5d") or not isinstance(assets, list)
            or not assets or len(set(assets)) != len(assets)
            or any(not isinstance(a, str) or not a for a in assets)):
        raise ValueError("hidden synthetic event requires explicit asset/horizon contract")
    if (sigma is not None and (
            isinstance(sigma, bool) or type(sigma) not in (int, float)
            or not np.isfinite(sigma) or sigma <= 0)):
        raise ValueError("invalid synthetic analog kernel bandwidth")
    if top_k is not None and (type(top_k) is not int or top_k < 1):
        raise ValueError("invalid synthetic analog contributing event count")
    if type(events) is not list or not 1 <= len(events) <= 10000:
        raise ValueError("synthetic analog requires bounded historical events")
    if len({e.event_id for e in events}) != len(events):
        raise ValueError("duplicate synthetic historical event identity")
    # A nominally ZERO-confidence event must not set the historical center,
    # factor scales or automatic kernel bandwidth of *positive* contributors.
    # Doing this after distance fitting can materially change predictions,
    # despite that event's final weight being exactly zero.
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
        value = getattr(e, "confidence", None)
        if (type(value) not in (int, float) or not 0 <= value <= 1
                or not isfinite(value)):
            raise ValueError("invalid synthetic event confidence")
        if value > 0:
            eligible.append(e)
    if not eligible:
        raise ValueError("synthetic analog lacks positive finite event weights")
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
    w = w / total_weight
    mat = build_event_matrix([e for e in events if e.event_id in w.index],
                             assets, horizon=horizon).reindex(w.index)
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
    return {"weights": w, "response": blended, "contributors": contrib,
            "ess": float(ess), "sigma": float(sigma),
            "horizon": horizon}


def similar_events(current_state: pd.Series, events: list[EventRecord],
                   n: int = 5) -> pd.DataFrame:
    """Closest historical events by latent-state distance."""
    d = state_distances(current_state, events)
    d = d.replace([np.inf, -np.inf], np.nan).dropna().nsmallest(n)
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
