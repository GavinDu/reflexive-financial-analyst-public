"""Hidden-factor discovery loop.

similar events -> divergent outcomes -> find the missing variable.

Two utilities:
  1. unexplained_events(): cluster events by latent-state similarity;
     flag clusters whose target-asset outcomes disperse widely -- the
     scent of an unmeasured factor.
  2. propose_candidate_factors(): correlate event-window residuals with
     candidate explanatory series; rank candidates by how much of the
     "unexplained" they explain.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from .events import EventRecord


def unexplained_events(events: list[EventRecord], target: str,
                       n_clusters: int = 6,
                       disp_thresh: float = 0.02) -> pd.DataFrame:
    """Flag state-clusters with anomalously dispersed target outcomes."""
    from .events import build_event_matrix
    from .synthetic import _state_matrix
    sm = _state_matrix(events)
    if len(sm) < n_clusters * 2:
        return pd.DataFrame()
    z = (sm - sm.mean()) / sm.std().replace(0, np.nan)
    d = pdist(z.fillna(0.0).values, metric="euclidean")
    labels = fcluster(linkage(np.nan_to_num(d, nan=1.0), method="average"),
                      n_clusters, criterion="maxclust")
    mat = build_event_matrix(events, [target], horizon="5d")
    rows = []
    for c in range(1, n_clusters + 1):
        ids = sm.index[labels == c]
        outs = mat.loc[mat.index.intersection(ids), target].dropna()
        if len(outs) < 3:
            continue
        rows.append({
            "cluster": c,
            "n_events": len(outs),
            "outcome_std": round(float(outs.std()), 5),
            "outcome_range": round(float(outs.max() - outs.min()), 5),
            "unexplained": bool(outs.std() > disp_thresh),
            "event_ids": ",".join(outs.index),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("outcome_std", ascending=False
                            ).reset_index(drop=True)
    return df


def propose_candidate_factors(events: list[EventRecord], target: str,
                              candidates: pd.DataFrame,
                              horizon: int = 5) -> pd.DataFrame:
    """Rank candidate series by correlation with event residuals.

    For each event, the residual = target's factor-neutral 5d response
    minus the mean response of its state-cluster peers. Candidates whose
    event-window moves correlate with these residuals are proposed as
    possible missing factors -- to be validated, not trusted.
    """
    from .events import build_event_matrix
    mat = build_event_matrix(events, [target], horizon=f"{horizon}d"
                             if horizon != 5 else "5d")
    y = mat[target].dropna()
    if len(y) < 5:
        return pd.DataFrame()
    resid = y - y.mean()
    rows = []
    for name in candidates.columns:
        xs = []
        for eid in resid.index:
            e = next(e for e in events if e.event_id == eid)
            win = candidates[name].loc[e.date: e.date + pd.Timedelta(days=horizon)]
            if len(win) == 0:
                xs.append(np.nan)
            else:
                xs.append(float(win.iloc[-1] - win.iloc[0]))
        xs = pd.Series(xs, index=resid.index)
        m = resid.notna() & xs.notna()
        if m.sum() < 5:
            continue
        corr = resid[m].corr(xs[m])
        rows.append({"candidate": name,
                     "corr_with_residual": round(float(corr), 3)
                     if pd.notna(corr) else 0.0,
                     "n_events": int(m.sum())})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["abs_corr"] = df["corr_with_residual"].abs()
        df = df.sort_values("abs_corr", ascending=False
                            ).drop(columns="abs_corr").reset_index(drop=True)
    return df
