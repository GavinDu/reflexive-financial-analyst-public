"""Walk-forward test of the research hypothesis.

Question: does conditioning on cross-asset event structure improve
forward-return density forecasts vs the unconditional baseline?

Method (anchored, research-only): at each evaluation date t, build the
synthetic event from events strictly before t, form the conditional
forward-return distribution for the target from history before t, and
score the realized forward return under conditional vs unconditional
densities (Gaussian KDE log-likelihood). Positive sample ll_gain is a
descriptive statistic, NOT verified causal/alpha information; historical
first-known news-to-session mapping remains separate issue #192.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde


def _validate_walk_forward_source(
    close: pd.DataFrame, target: str, *,
    horizon: int, step: int, n_factors: int,
    min_events: int, z_thresh: float, min_assets: int,
    shrink_k: float | None,
) -> None:
    """Deny incomplete, overlapping or untyped research observations.

    This validates the *provided* panel; it cannot attest that every true
    exchange session or original historical vendor revision is present.
    """
    if (not isinstance(close, pd.DataFrame) or close.empty
            or not isinstance(close.index, pd.DatetimeIndex)
            or close.index.hasnans or not close.index.is_unique
            or not close.index.is_monotonic_increasing
            or not close.columns.is_unique
            or any(not isinstance(asset, str) or not asset.strip()
                   for asset in close.columns)
            or not isinstance(target, str) or target == "^VIX"
            or target not in close.columns):
        raise ValueError("hidden walk-forward requires ordered unique dated asset price panel")
    assets = [asset for asset in close.columns if asset != "^VIX"]
    if (any(getattr(dtype, "kind", "") not in "iuf"
            for dtype in close[assets].dtypes)
            or not len(assets)):
        raise ValueError("hidden walk-forward prices must be typed numeric observations")
    values = close[assets].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("hidden walk-forward prices must be complete finite positive observations")
    index = close.index
    sessions = (index.tz_convert("UTC").normalize()
                if index.tz is not None else index.normalize())
    if not sessions.is_unique:
        raise ValueError("hidden walk-forward requires one EOD observation per UTC session")
    if (type(horizon) is not int or not 1 <= horizon <= 252
            or type(step) is not int or step < horizon
            or type(n_factors) is not int or not 1 <= n_factors <= len(assets)
            or type(min_events) is not int or not 1 <= min_events <= 100000
            or type(min_assets) is not int or not 1 <= min_assets <= len(assets)
            or isinstance(z_thresh, bool)
            or type(z_thresh) not in (int, float)
            or not np.isfinite(z_thresh) or z_thresh <= 0
            or (shrink_k is not None and (
                isinstance(shrink_k, bool)
                or type(shrink_k) not in (int, float)
                or not np.isfinite(shrink_k) or shrink_k <= 0))):
        raise ValueError("invalid or overlapping hidden walk-forward research protocol")



def _validate_news_observation_clock(close, venue_calendar, observed_bars):
    """Historical research shim; source-receipt contract belongs to data layer."""
    from data_loader.market_calendar import validate_observed_eod_panel
    return validate_observed_eod_panel(close, venue_calendar, observed_bars)


def _forward_returns(close: pd.Series, horizon: int) -> pd.Series:
    return close.shift(-horizon) / close - 1


def walk_forward_event_score(close: pd.DataFrame, target: str,
                             horizon: int = 5, step: int = 63,
                             n_factors: int = 5,
                             min_events: int = 8,
                             z_thresh: float = 3.0,
                             min_assets: int = 3,
                             shrink_k: float | None = None,
                             news_db=None, *, venue_calendar=None,
                             observed_bars=None) -> pd.DataFrame:
    """Anchored walk-forward log-likelihood comparison.

    shrink_k: if set, the conditional density is shrunk toward the
    unconditional as  a * p_cond + (1-a) * p_uncond  with
    a = ESS / (ESS + shrink_k). The conditional KDE is estimated from
    few effective observations, so unshrunk it is overconfident;
    shrinkage prices in that estimation variance.
    """
    _validate_walk_forward_source(
        close, target, horizon=horizon, step=step, n_factors=n_factors,
        min_events=min_events, z_thresh=z_thresh, min_assets=min_assets,
        shrink_k=shrink_k,
    )
    if news_db is not None:
        if horizon != 5:
            raise ValueError("news folds currently require a five-session event model")
        source_cutoffs = _validate_news_observation_clock(
            close.drop(columns=["^VIX"], errors="ignore"),
            venue_calendar, observed_bars,
        )
    from .events import detect_price_shocks, events_from_newsdb, make_events
    from .factors import (estimate_betas, extract_latent_factors,
                          factor_neutral_returns)
    from .synthetic import synthetic_event

    assets = [c for c in close.columns if c != "^VIX"]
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
            # Latest actual source receipt for this completed venue bar,
            # never a fabricated UTC localization or a future source version.
            cutoff = source_cutoffs[t]
            raw += events_from_newsdb(
                news_db, hist[assets], available_asof=cutoff.to_pydatetime(),
                venue_calendar=venue_calendar, observed_bars=observed_bars,
                reference_asset=target,
            )
        evs = make_events(raw, neutral, fac)
        evs = [e for e in evs if e.date < t - pd.Timedelta(days=horizon)]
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
                     "ess": round(ess, 1),
                     "news_clock_schema": (
                         "rfa/hidden-news-fold-clock/1" if news_db is not None
                         else "price-only"),
                     "calendar_sha256": (
                         venue_calendar.source_sha256 if news_db is not None
                         else None)})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["cum_ll_gain"] = df["ll_gain"].cumsum().round(4)
    return df


def summarize_walk_forward(df: pd.DataFrame) -> dict:
    """Descriptive OOS score only; never validate hidden-factor alpha.

    A positive sample mean on one or a few folds is not evidence of
    independent, source-witnessed predictive or economic benefit.
    """
    if (not isinstance(df, pd.DataFrame)
            or not {"date", "ll_gain"}.issubset(df.columns)
            or not df.columns.is_unique
            or not pd.api.types.is_datetime64_any_dtype(df["date"])
            or getattr(df["ll_gain"].dtype, "kind", "") not in "iuf"):
        raise ValueError("hidden OOS summary requires dated numeric fold evidence")
    dates = pd.DatetimeIndex(df["date"])
    if (dates.hasnans or not dates.is_unique
            or not dates.is_monotonic_increasing):
        raise ValueError("hidden OOS summary fold dates must be unique and ordered")
    measured = df["ll_gain"].to_numpy(dtype=float)
    if not np.isfinite(measured).all():
        raise ValueError("hidden OOS summary log scores must be finite")
    result = {
        "n_folds": len(measured),
        "performance_verdict": "INCONCLUSIVE",
        "original_market_pit_attested": False,
        "independent_event_clusters_attested": False,
        "multiple_trial_adjustment_attested": False,
        "broker_execution_allowed": False,
        "promotion_authorized": False,
    }
    if len(measured) == 0:
        return {**result, "verdict": "INCONCLUSIVE (no OOS folds)"}
    mean = float(measured.mean())
    result.update({
        "mean_ll_gain": round(mean, 4),
        "hit_rate": round(float((measured > 0).mean()), 3),
        "total_ll_gain": round(float(measured.sum()), 3),
        "positive_folds": int((measured > 0).sum()),
        "descriptive_mean_log_score_only": True,
    })
    if len(measured) < 8:
        return {**result, "verdict": "INCONCLUSIVE (too few OOS folds)"}
    label = ("modeled positive pattern (unverified)"
             if mean > 0.02 else
             "modeled negative pattern (unverified)"
             if mean < -0.02 else
             "no clear modeled pattern")
    return {**result, "verdict": label}
