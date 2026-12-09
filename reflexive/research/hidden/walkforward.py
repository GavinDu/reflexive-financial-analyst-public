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

import logging

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde


def _validate_walk_forward_source(
    close: pd.DataFrame,
    target: str,
    *,
    horizon: int,
    step: int,
    n_factors: int,
    min_events: int,
    z_thresh: float,
    min_assets: int,
    shrink_k: float | None,
) -> None:
    """Deny incomplete, overlapping or untyped research observations.

    This validates the *provided* panel; it cannot attest that every true
    exchange session or original historical vendor revision is present.
    """
    if (
        not isinstance(close, pd.DataFrame)
        or close.empty
        or not isinstance(close.index, pd.DatetimeIndex)
        or close.index.hasnans
        or not close.index.is_unique
        or not close.index.is_monotonic_increasing
        or not close.columns.is_unique
        or any(
            not isinstance(asset, str) or not asset.strip() for asset in close.columns
        )
        or not isinstance(target, str)
        or target == "^VIX"
        or target not in close.columns
    ):
        raise ValueError(
            "hidden walk-forward requires ordered unique dated asset price panel"
        )
    assets = [asset for asset in close.columns if asset != "^VIX"]
    if any(
        getattr(dtype, "kind", "") not in "iuf" for dtype in close[assets].dtypes
    ) or not len(assets):
        raise ValueError(
            "hidden walk-forward prices must be typed numeric observations"
        )
    values = close[assets].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(
            "hidden walk-forward prices must be complete finite positive observations"
        )
    index = close.index
    sessions = (
        index.tz_convert("UTC").normalize()
        if index.tz is not None
        else index.normalize()
    )
    if not sessions.is_unique:
        raise ValueError(
            "hidden walk-forward requires one EOD observation per UTC session"
        )
    if (
        type(horizon) is not int
        or not 1 <= horizon <= 252
        or type(step) is not int
        or step < horizon
        or type(n_factors) is not int
        or not 1 <= n_factors <= len(assets)
        or type(min_events) is not int
        or not 1 <= min_events <= 100000
        or type(min_assets) is not int
        or not 1 <= min_assets <= len(assets)
        or isinstance(z_thresh, bool)
        or type(z_thresh) not in (int, float)
        or not np.isfinite(z_thresh)
        or z_thresh <= 0
        or (
            shrink_k is not None
            and (
                isinstance(shrink_k, bool)
                or type(shrink_k) not in (int, float)
                or not np.isfinite(shrink_k)
                or shrink_k <= 0
            )
        )
    ):
        raise ValueError("invalid or overlapping hidden walk-forward research protocol")


def _forward_returns(close: pd.Series, horizon: int) -> pd.Series:
    return close.shift(-horizon) / close - 1


def _frozen_fold_audit_identity(fold, returns: pd.DataFrame, *,
                                decision_asof: pd.Timestamp,
                                assets: list[str], n_factors: int,
                                horizon: int) -> dict:
    """Require the model's *local* training basis to match this exact fold.

    Local digests are research artifacts, not vendor first-known attestations.
    Reject mixed factor coordinates/heldout dates before recording any scored
    or insufficient-event fold as an apparently reproducible experiment.
    """
    required_cols = [f"LF{i + 1}" for i in range(n_factors)]
    train = returns.iloc[:-horizon]
    heldout = returns.iloc[-horizon:]
    model = getattr(fold, "model", None)
    digest = getattr(model, "training_digest_sha256", None)
    valid_digest = (type(digest) is str and len(digest) == 64 and
                    all(c in "0123456789abcdef" for c in digest))
    # Recompute the *canonical original pit_factors v1 source digest*, not
    # merely trust a caller-provided SHA-looking string. A source edit after
    # fitting cannot reuse a prior fold model witness in the audit.
    header = json.dumps({
        "schema": "rfa/frozen-latent-pca/1", "assets": list(returns.columns),
        "cutoff": train.index[-1].tz_convert("UTC").isoformat(),
        "sessions": train.index.tz_convert("UTC").asi8.tolist(),
        "n_factors": n_factors,
    }, sort_keys=True, separators=(",", ":"))
    data = np.ascontiguousarray(train.to_numpy(dtype=np.float64).astype("<f8", copy=False))
    expected_digest = sha256(header.encode("utf-8") + b"\x00" + data.tobytes()).hexdigest()
    components = getattr(model, "components", None)
    scales = getattr(model, "factor_scales", None)
    means = getattr(model, "means", None)
    asset_scales = getattr(model, "asset_scales", None)
    def clock(value, expected):
        return (isinstance(value, pd.Timestamp) and not pd.isna(value)
                and value.tz is not None and
                value.tz_convert("UTC") == expected.tz_convert("UTC"))
    if (not valid_digest or digest != expected_digest
            or not isinstance(components, tuple) or len(components) != n_factors
            or any(not isinstance(row, tuple) or len(row) != len(assets)
                   for row in components)
            or not isinstance(scales, tuple) or len(scales) != n_factors
            or not isinstance(means, tuple) or len(means) != len(assets)
            or not isinstance(asset_scales, tuple) or len(asset_scales) != len(assets)
            or getattr(fold, "schema", None) != "rfa/frozen-fold-projection/1"
            or getattr(model, "schema", None) != "rfa/frozen-latent-pca/1"
            or getattr(model, "assets", None) != tuple(assets)
            or type(getattr(model, "n_train_sessions", None)) is not int
            or model.n_train_sessions != len(train)
            or not clock(getattr(model, "training_cutoff", None), train.index[-1])
            or not clock(getattr(model, "last_train_bar", None), train.index[-1])
            or not clock(getattr(fold, "last_label_mature_train_bar", None), train.index[-1])
            or not clock(getattr(fold, "decision_asof", None), decision_asof)
            or getattr(fold, "label_horizon_sessions", None) != horizon
            or getattr(model, "source_first_known_attested", None) is not False
            or getattr(model, "broker_execution_allowed", None) is not False
            or getattr(fold, "original_source_first_known_attested", None) is not False
            or getattr(fold, "broker_execution_allowed", None) is not False
            or getattr(fold, "promotion_authorized", None) is not False):
        raise ValueError("audited frozen fold model/source identity mismatch")
    train_scores = getattr(fold, "train_scores", None)
    heldout_scores = getattr(fold, "heldout_scores", None)
    scores = getattr(fold, "scores", None)
    if (not isinstance(train_scores, pd.DataFrame)
            or not isinstance(heldout_scores, pd.DataFrame)
            or not isinstance(scores, pd.DataFrame)
            or not train_scores.index.equals(train.index)
            or not heldout_scores.index.equals(heldout.index)
            or not scores.index.equals(returns.index)
            or list(train_scores.columns) != required_cols
            or list(heldout_scores.columns) != required_cols
            or list(scores.columns) != required_cols
            or not np.isfinite(scores.to_numpy(dtype=float)).all()
            or not scores.equals(pd.concat([train_scores, heldout_scores]))):
        raise ValueError("audited frozen fold score index/basis mismatch")
    # Validate that the *same* frozen means, scales and loadings numerically
    # generate all train AND heldout scores. Matching digests/labels alone
    # cannot prevent a different basis from being silently mixed into events.
    try:
        m = np.asarray(means, dtype=float)
        a = np.asarray(asset_scales, dtype=float)
        c = np.asarray(components, dtype=float)
        f = np.asarray(scales, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("audited frozen fold model parameter basis mismatch") from exc
    if (m.shape != (len(assets),) or a.shape != (len(assets),)
            or c.shape != (n_factors, len(assets)) or f.shape != (n_factors,)
            or not np.isfinite(m).all() or not np.isfinite(a).all()
            or not np.isfinite(c).all() or not np.isfinite(f).all()
            or (a <= 0).any() or (f <= 0).any()):
        raise ValueError("audited frozen fold model parameter basis mismatch")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        projected = ((returns.to_numpy(dtype=float) - m) / a) @ c.T / f
    if (not np.isfinite(projected).all()
            or not np.allclose(scores.to_numpy(dtype=float), projected,
                               atol=1e-12, rtol=1e-12)):
        raise ValueError("audited frozen fold projected scores mismatch")
    return {
        "fold_model_schema": model.schema,
        "fold_training_sha256": digest,
        "fold_train_end": train.index[-1].isoformat(),
        "fold_heldout_start": heldout.index[0].isoformat(),
        "fold_heldout_end": heldout.index[-1].isoformat(),
        "fold_model_assets": list(model.assets),
        "fold_factor_columns": required_cols,
        # Independently re-fitted PCA factors cannot be compared across
        # folds by identical LF numbers without an approved alignment map.
        "fold_basis_comparable_across_folds": False,
    }

def walk_forward_event_score(
    close: pd.DataFrame,
    target: str,
    horizon: int = 5,
    step: int = 63,
    n_factors: int = 5,
    min_events: int = 8,
    z_thresh: float = 3.0,
    min_assets: int = 3,
    shrink_k: float | None = None,
    news_db=None,
) -> pd.DataFrame:
    """Anchored walk-forward log-likelihood comparison.

    shrink_k: if set, the conditional density is shrunk toward the
    unconditional as  a * p_cond + (1-a) * p_uncond  with
    a = ESS / (ESS + shrink_k). The conditional KDE is estimated from
    few effective observations, so unshrunk it is overconfident;
    shrinkage prices in that estimation variance.
    """
    """Anchored walk-forward log-likelihood comparison."""
    _validate_walk_forward_source(
        close,
        target,
        horizon=horizon,
        step=step,
        n_factors=n_factors,
        min_events=min_events,
        z_thresh=z_thresh,
        min_assets=min_assets,
        shrink_k=shrink_k,
    )
    from .events import detect_price_shocks, events_from_newsdb, make_events
    from .factors import estimate_betas, extract_latent_factors, factor_neutral_returns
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
        raw = detect_price_shocks(
            hist[assets], z_thresh=z_thresh, min_assets=min_assets
        )
        if news_db is not None:
            # Naive date-only fold timestamps use conservative UTC midnight,
            # never an invented 16:00 venue close or a later news revision.
            cutoff = pd.Timestamp(t)
            if cutoff.tzinfo is None:
                cutoff = cutoff.tz_localize("UTC")
            raw += events_from_newsdb(
                news_db, hist[assets], available_asof=cutoff.to_pydatetime()
            )
        evs = make_events(raw, neutral, fac)
        evs = [e for e in evs if e.date < t - pd.Timedelta(days=horizon)]
        if len(evs) < min_events:
            continue
        fstate = fac.loc[t] if t in fac.index else fac.iloc[-1]
        try:
            syn = synthetic_event(fstate, evs, assets, horizon="5d", top_k=12)
        except ValueError as exc:
            logging.getLogger(__name__).debug(
                "skip synthetic event with invalid fold inputs: %s", exc
            )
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
            kde_c = gaussian_kde(fwd[mask].values, weights=w[mask].values)
            kde_u = gaussian_kde(fwd.values)
        except (ValueError, np.linalg.LinAlgError) as exc:
            logging.getLogger(__name__).debug("skip singular conditional KDE fold: %s", exc)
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
        rows.append(
            {
                "date": t,
                "ll_cond": round(ll_c, 4),
                "ll_uncond": round(ll_u, 4),
                "ll_gain": round(ll_c - ll_u, 4),
                "n_events": len(evs),
                "ess": round(ess, 1),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["cum_ll_gain"] = df["ll_gain"].cumsum().round(4)
    return df


def summarize_walk_forward(df: pd.DataFrame) -> dict:
    """Descriptive OOS score only; never validate hidden-factor alpha.

    A positive sample mean on one or a few folds is not evidence of
    independent, source-witnessed predictive or economic benefit.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("hidden OOS summary requires a pandas DataFrame")
    if (
        not {"date", "ll_gain"}.issubset(df.columns)
        or not df.columns.is_unique
        or not pd.api.types.is_datetime64_any_dtype(df["date"])
        or getattr(df["ll_gain"].dtype, "kind", "") not in "iuf"
    ):
        raise ValueError("hidden OOS summary requires dated numeric fold evidence")
    dates = pd.DatetimeIndex(df["date"])
    if dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing:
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
    result.update(
        {
            "mean_ll_gain": round(mean, 4),
            "hit_rate": round(float((measured > 0).mean()), 3),
            "total_ll_gain": round(float(measured.sum()), 3),
            "positive_folds": int((measured > 0).sum()),
            "descriptive_mean_log_score_only": True,
        }
    )
    if len(measured) < 8:
        return {**result, "verdict": "INCONCLUSIVE (too few OOS folds)"}
    label = (
        "modeled positive pattern (unverified)"
        if mean > 0.02
        else "modeled negative pattern (unverified)"
        if mean < -0.02
        else "no clear modeled pattern"
    )
    return {**result, "verdict": label}
