"""Walk-forward test of the research hypothesis.

Question: does conditioning on cross-asset event structure improve
forward-return density forecasts vs the unconditional baseline?

Method (anchored, no look-ahead): at each evaluation date t, build the
synthetic event from events strictly before t, form the conditional
forward-return distribution for the target from history before t, and
score the realized forward return under conditional vs unconditional
densities (Gaussian KDE log-likelihood). Positive mean ll_gain = the
event structure carries information.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde


def _forward_returns(close: pd.Series, horizon: int) -> pd.Series:
    return close.shift(-horizon) / close - 1


def event_response_matured(price_index: pd.Index,
                           event_date: pd.Timestamp, horizon: int) -> bool:
    """An h-session response needs h observed bars, not h calendar days."""
    if horizon < 1 or not price_index.is_unique or not price_index.is_monotonic_increasing:
        raise ValueError("invalid event response session index or horizon")
    if event_date not in price_index:
        return False
    pos = price_index.get_loc(event_date)
    return isinstance(pos, (int, np.integer)) and pos + horizon <= len(price_index)


def walk_forward_event_score(close: pd.DataFrame, target: str,
                             horizon: int = 5, step: int = 63,
                             n_factors: int = 5,
                             min_events: int = 8,
                             z_thresh: float = 3.0,
                             min_assets: int = 3,
                             shrink_k: float | None = None,
                             news_db=None) -> pd.DataFrame:
    """Anchored walk-forward log-likelihood comparison.

    shrink_k: if set, the conditional density is shrunk toward the
    unconditional as  a * p_cond + (1-a) * p_uncond  with
    a = ESS / (ESS + shrink_k). The conditional KDE is estimated from
    few effective observations, so unshrunk it is overconfident;
    shrinkage prices in that estimation variance.
    """
    """Anchored walk-forward log-likelihood comparison."""
    from .events import detect_price_shocks, events_from_newsdb, make_events
    from .factors import (estimate_betas, extract_latent_factors,
                          factor_neutral_returns)
    from .synthetic import synthetic_event

    assets = [c for c in close.columns if c != "^VIX"]
    rets = close[assets].pct_change()
    rows = []
    dates = close.index
    for i in range(252 + horizon, len(dates) - horizon, step):
        t = dates[i]
        hist = close.loc[:t]
        if len(hist) < 300:
            continue
        # --- past-only pipeline ---
        r = hist[assets].pct_change().dropna(how="all")
        fac, _, _ = extract_latent_factors(r.fillna(0.0), n_factors)
        betas = estimate_betas(r.fillna(0.0), fac)
        neutral = factor_neutral_returns(r.fillna(0.0), betas, fac)
        raw = detect_price_shocks(hist[assets], z_thresh=z_thresh,
                                  min_assets=min_assets)
        if news_db is not None:
            raw += events_from_newsdb(news_db, hist[assets])
        evs = make_events(raw, neutral, fac)
        # The event-day return is part of its h-session response. A
        # calendar-day duration does NOT prove all h market sessions exist.
        # At a decision after close t, only fully matured responses may
        # become training observations.
        evs = [e for e in evs if event_response_matured(
            hist.index, e.date, horizon)]
        if len(evs) < min_events:
            continue
        fstate = fac.loc[t] if t in fac.index else fac.iloc[-1]
        try:
            syn = synthetic_event(fstate, evs, assets, horizon="5d",
                                  top_k=12)
        except ValueError:
            continue
        # conditional density: event-weighted historical forward returns
        fwd = _forward_returns(hist[target], horizon).dropna()
        # map event weights onto dates via contributor event dates
        wmap = {}
        for _, row in syn["contributors"].iterrows():
            e = next(e for e in evs if e.event_id == row["event_id"])
            wmap[e.date] = wmap.get(e.date, 0.0) + row["weight"]
        w = pd.Series(wmap).reindex(fwd.index).fillna(0.0)
        # spread each event's weight over its forward window (soft)
        w = w.rolling(horizon, min_periods=1).mean()
        mask = (w > 0) & fwd.notna()
        if mask.sum() < 30 or fwd.notna().sum() < 100:
            continue
        try:
            kde_c = gaussian_kde(fwd[mask].values,
                                 weights=w[mask].values)
            kde_u = gaussian_kde(fwd.values)
        except Exception:
            continue
        realized = float(_forward_returns(close[target], horizon).loc[t])
        if not np.isfinite(realized):
            continue
        p_cond = float(kde_c(realized)[0])
        p_uncond = float(kde_u(realized)[0])
        ess = float(1.0 / ((w[mask] / w[mask].sum()) ** 2).sum())
        if shrink_k is not None:
            a = ess / (ess + shrink_k)
            p_cond = a * p_cond + (1 - a) * p_uncond
        ll_c = float(np.log(max(p_cond, 1e-12)))
        ll_u = float(np.log(max(p_uncond, 1e-12)))
        rows.append({"date": t, "ll_cond": round(ll_c, 4),
                     "ll_uncond": round(ll_u, 4),
                     "ll_gain": round(ll_c - ll_u, 4),
                     "n_events": len(evs),
                     "ess": round(ess, 1)})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["cum_ll_gain"] = df["ll_gain"].cumsum().round(4)
    return df


def summarize_walk_forward(df: pd.DataFrame) -> dict:
    """One-line verdict on the research question."""
    if df.empty:
        return {"verdict": "insufficient data", "n_folds": 0}
    g = df["ll_gain"]
    return {
        "n_folds": len(df),
        "mean_ll_gain": round(float(g.mean()), 4),
        "hit_rate": round(float((g > 0).mean()), 3),
        "total_ll_gain": round(float(g.sum()), 3),
        "verdict": ("conditioning helps" if g.mean() > 0.02
                    else "no clear gain" if g.mean() > -0.02
                    else "conditioning hurts"),
    }
