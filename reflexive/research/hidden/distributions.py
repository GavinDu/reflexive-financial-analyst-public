"""Distribution comparison with KL divergence.

The core measurement: how much does conditioning on the (synthetic) event
change an asset's forward-return distribution?

    KL( P_cond || P_uncond )  =  information the event carries

Large KL = the event regime really is different for this asset.
KL ~ 0  = conditioning buys nothing over the unconditional view.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import entropy


def _hist(x: np.ndarray, bins: int, range_: tuple | None,
          weights: np.ndarray | None = None, eps: float = 1e-10):
    h, edges = np.histogram(x, bins=bins, range=range_, weights=weights,
                            density=False)
    p = h.astype(float) / h.sum() if h.sum() > 0 else \
        np.full(bins, 1.0 / bins)
    return np.clip(p, eps, None) / np.clip(p, eps, None).sum(), edges


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """KL(p || q) in nats; reject malformed or zero-mass distributions.

    Positive mass against zero reference support has mathematically infinite
    divergence; do not hide that fact with an arbitrary epsilon here.
    """
    p, q = np.asarray(p), np.asarray(q)
    if (p.ndim != 1 or q.shape != p.shape or not p.size
            or p.dtype.kind not in "iuf" or q.dtype.kind not in "iuf"
            or not np.isfinite(p).all() or not np.isfinite(q).all()
            or (p < 0).any() or (q < 0).any()
            or p.max() <= 0 or q.max() <= 0):
        raise ValueError("KL requires finite nonnegative vectors with positive mass")
    # Rescale before SciPy normalizes: a sum of finite masses can overflow.
    return float(entropy(p / p.max(), q / q.max()))


def conditional_distributions(forward_returns: pd.DataFrame,
                              event_weights: pd.Series,
                              bins: int = 40) -> pd.DataFrame:
    """Per asset: KL(conditional || unconditional) + moment shifts.

    forward_returns: T x N realized h-day forward returns.
    event_weights:   weights over the T dates (from the synthetic event:
                     how relevant each historical date's forward return is
                     to today's hypothesized event).
    """
    rows = []
    for a in forward_returns.columns:
        x = forward_returns[a].dropna().values
        if len(x) < 50:
            continue
        w = event_weights.reindex(
            forward_returns[a].dropna().index).fillna(0.0).values
        if w.sum() <= 0:
            continue
        lo, hi = np.percentile(x, [0.5, 99.5])
        p, _ = _hist(x, bins, (lo, hi), weights=w)
        q, _ = _hist(x, bins, (lo, hi))
        kl = kl_divergence(p, q)
        mu_c = np.average(x, weights=w)
        mu_u = x.mean()
        sd_u = x.std() or 1.0
        rows.append({
            "asset": a,
            "kl_cond_vs_uncond": round(kl, 4),
            "mean_shift_sigma": round((mu_c - mu_u) / sd_u, 3),
            "cond_mean": round(float(mu_c), 5),
            "uncond_mean": round(float(mu_u), 5),
            "ess": round(float(1.0 / ((w / w.sum()) ** 2).sum()), 1),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("kl_cond_vs_uncond", ascending=False
                            ).reset_index(drop=True)
    return df


def scenario_mixture(forward_returns: pd.Series,
                     event_weights: pd.Series,
                     labels: tuple[str, str, str] = ("bear", "base", "bull")
                     ) -> dict:
    """Descriptive weighted scenarios; insufficient conditional support is inconclusive."""
    if (not isinstance(event_weights, pd.Series) or not event_weights.index.is_unique
            or getattr(event_weights.dtype, "kind", "") not in "iuf"
            or not np.isfinite(event_weights.to_numpy(dtype=float)).all()
            or (event_weights < 0).any()):
        raise ValueError("invalid scenario weights")
    if (not isinstance(forward_returns, pd.Series) or not forward_returns.index.is_unique
            or getattr(forward_returns.dtype, "kind", "") not in "iuf"):
        raise ValueError("invalid scenario forward returns")
    x = forward_returns.dropna()
    if not np.isfinite(x.to_numpy(dtype=float)).all():
        raise ValueError("invalid scenario forward returns")
    w = event_weights.reindex(x.index, fill_value=0.0).astype(float)
    # Zero mass is not conditional evidence. Never substitute uniform weights.
    positive = w > 0
    x, w = x.loc[positive], w.loc[positive]
    if w.empty:
        return {"scenarios": [], "status": "INCONCLUSIVE_NO_POSITIVE_CONDITIONAL_SUPPORT"}
    w = w / w.max()
    w = w / w.sum()
    order = np.argsort(x.to_numpy(), kind="stable")
    xs, ws = x.to_numpy()[order], w.to_numpy()[order]
    cuts = np.searchsorted(np.cumsum(ws), [1 / 3, 2 / 3], side="right")
    segs, wsegs = np.split(xs, cuts), np.split(ws, cuts)
    # A dominant observation can cross both boundaries. Do not invent a
    # third scenario or normalize an empty/zero-mass bucket.
    if any(len(s) == 0 or round(float(s.sum()), 3) <= 0 for s in wsegs):
        return {"scenarios": [], "status": "INCONCLUSIVE_INSUFFICIENT_SCENARIO_BUCKETS"}
    out = {"scenarios": [], "status": "MODELED_CONDITIONAL_SCENARIOS_ONLY"}
    for lab, s_vals, s_w in zip(labels, segs, wsegs, strict=True):
        mean = float(np.average(s_vals, weights=s_w))
        if not np.isfinite(mean):
            raise ValueError("nonfinite scenario weighted return")
        out["scenarios"].append({
            "label": lab,
            "probability": round(float(s_w.sum()), 3),
            "mean_return": round(mean, 5),
        })
    tot = sum(s["probability"] for s in out["scenarios"])
    for s in out["scenarios"]:
        s["probability"] = round(s["probability"] / tot, 3)
    return out


def event_response_kl(event_matrix: pd.DataFrame) -> pd.DataFrame:
    """Pairwise KL between events' cross-asset response distributions.

    Answers "how similar are these two events as market phenomena" in
    distribution space -- complements the state-distance metric.
    """
    ids = list(event_matrix.index)
    rows = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a = event_matrix.loc[ids[i]].dropna().values
            b = event_matrix.loc[ids[j]].dropna().values
            if len(a) < 5 or len(b) < 5:
                continue
            lo = min(a.min(), b.min())
            hi = max(a.max(), b.max())
            if hi <= lo:
                continue
            pa, _ = _hist(a, 20, (lo, hi))
            pb, _ = _hist(b, 20, (lo, hi))
            rows.append({"event_a": ids[i], "event_b": ids[j],
                         "kl_sym": round((kl_divergence(pa, pb)
                                          + kl_divergence(pb, pa)) / 2, 4)})
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("kl_sym").reset_index(drop=True)
    return df
