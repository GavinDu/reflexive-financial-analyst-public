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

import json
from hashlib import sha256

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
    # A complete finite close panel does NOT guarantee representable derived
    # one-session returns or H-session economic labels. Validate the entire
    # supplied evaluation cohort before any dated candidate is evaluated;
    # never cherry-pick the folds whose labels did not overflow.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        observed_daily = close[assets].pct_change(fill_method=None)
        observed_forward = close[target].shift(-horizon) / close[target] - 1
    if not np.isfinite(observed_daily.iloc[1:].to_numpy(dtype=float)).all():
        raise ValueError("hidden walk-forward nonfinite observed derived returns: one-session")
    # Only the final H forward labels are structurally unknown; every earlier
    # label has H actual source rows and must be a finite measured return.
    if not np.isfinite(observed_forward.iloc[:-horizon].to_numpy(dtype=float)).all():
        raise ValueError("hidden walk-forward nonfinite observed forward labels")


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
        "sessions": train.index.tz_convert("UTC").as_unit("ns").asi8.tolist(),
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


def walk_forward_event_score(close: pd.DataFrame, target: str,
                             horizon: int = 5, step: int = 63,
                             n_factors: int = 5,
                             min_events: int = 8,
                             z_thresh: float = 3.0,
                             min_assets: int = 3,
                             shrink_k: float | None = None,
                             news_db=None,
                             factor_basis: str = "retrospective",
                             *, fold_audit: list[dict] | None = None,
                             event_response_family: str = "legacy") -> pd.DataFrame:
    """Anchored walk-forward log-likelihood comparison.

    shrink_k: if set, the conditional density is shrunk toward the
    unconditional as  a * p_cond + (1-a) * p_uncond  with
    a = ESS / (ESS + shrink_k). The conditional KDE is estimated from
    few effective observations, so unshrunk it is overconfident;
    shrinkage prices in that estimation variance.
    """
    """Anchored walk-forward log-likelihood comparison."""
    # This research analog library implements 1d and 5d event responses.
    # A 21-session evaluation cannot borrow its 5d conditional density and
    # claim an aligned forward label. Build a versioned 21d experiment first.
    if type(event_response_family) is not str or event_response_family not in (
            "legacy", "typed_car_h5"):
        raise ValueError("hidden walk-forward requires an explicit supported event response family")
    # The new response family is opt-in and cannot be scored on a
    # retrospectively fitted PCA or retroactively published NewsDB event.
    # A time-zone-aware research source row is NOT a first-known venue receipt.
    if event_response_family == "typed_car_h5":
        if factor_basis != "train_frozen" or news_db is not None:
            raise ValueError(
                "typed CAR walk-forward requires train_frozen factors and no unverified news")
        if (not isinstance(close, pd.DataFrame)
                or not isinstance(close.index, pd.DatetimeIndex)
                or close.index.tz is None):
            raise ValueError("typed CAR walk-forward requires aware observed source clocks")
    if horizon != 5 or type(horizon) is not int:
        raise ValueError(
            "hidden walk-forward requires 5-session forecast/analog alignment")
    # Retrospective is retained only for compatibility with historical research;
    # it is NOT source-asof evidence. The opt-in train_frozen path imports the
    # one canonical, versioned, 1/5-label-embargo fold implementation.
    if type(factor_basis) is not str or factor_basis not in ("retrospective", "train_frozen"):
        raise ValueError("hidden walk-forward requires explicit factor basis mode")
    # Optional RESEARCH-ONLY diagnostic sink. Every scheduled fold gets an
    # entry before any skip or modeling failure; a terminal status is set if
    # a known exit path is reached. This list is mutable/unattested until it
    # is separately persisted and content-hashed by a trusted run evaluator.
    if fold_audit is not None and (type(fold_audit) is not list or fold_audit):
        raise ValueError("hidden walk-forward fold audit requires a new empty list")
    if factor_basis == "train_frozen" and (
            not isinstance(close, pd.DataFrame)
            or not isinstance(close.index, pd.DatetimeIndex)
            or close.index.tz is None):
        raise ValueError("frozen walk-forward requires timezone-aware source bars")
    # Frozen PCA does not make unverified news event timing point-in-time.
    # The current NewsDB mapper anchors events on published date rather than
    # the revision's first actually known, venue-actionable source receipt.
    # Until #192/#25 is integrated, do not allow that evidence family to
    # contaminate a historical train-frozen research fold.
    if factor_basis == "train_frozen" and news_db is not None:
        raise ValueError(
            "frozen walk-forward news requires verified first-known venue receipts")
    # Nominal daily labels are not source-observed time instants. Converting a
    # naive date to UTC midnight invents a release/availability clock; refuse
    # it before accessing any news or producing modeled factors. This remains
    # an interim research contract, NOT an authenticated venue-close receipt.
    if news_db is not None and (
            not isinstance(close, pd.DataFrame)
            or not isinstance(close.index, pd.DatetimeIndex)
            or close.index.tz is None):
        raise ValueError("news walk-forward requires timezone-aware news source clock")
    _validate_walk_forward_source(
        close, target, horizon=horizon, step=step, n_factors=n_factors,
        min_events=min_events, z_thresh=z_thresh, min_assets=min_assets,
        shrink_k=shrink_k,
    )
    from .events import (
        complete_response,
        detect_price_shocks,
        events_from_newsdb,
        make_events,
    )
    from .factors import estimate_betas, extract_latent_factors, factor_neutral_returns
    from .synthetic import synthetic_event

    assets = [c for c in close.columns if c != "^VIX"]
    rows = []
    dates = close.index
    for i in range(252 + horizon, len(dates) - horizon, step):
        t = dates[i]
        audit_record = None
        if fold_audit is not None:
            # Append before any dependency calls, including for warm-up
            # folds. An unexpected error remains "scheduled_unresolved" so
            # it cannot disappear from the observable cohort.
            audit_record = {
                "decision_date": t.isoformat(),
                "factor_basis": factor_basis,
                "status": "scheduled_unresolved",
                "eligible_events": 0,
                "conditional_samples": 0,
                "baseline_samples": 0,
                "original_source_first_known_attested": False,
                "promotion_authorized": False,
                "broker_execution_allowed": False,
            }
            if event_response_family == "typed_car_h5":
                # Expose units without claiming source custody or broker
                # permission. These may exist even when the fold is skipped.
                audit_record.update(
                    event_response_family="typed_car_h5",
                    event_response_schema=(
                        "rfa/event-response/arithmetic-residual-car/v1"),
                    density_label_schema=(
                        "rfa/event-response/raw-price-geometric-h5-decision-exclusive/v1"),
                    event_maturity_clock="inclusive_residual_and_exclusive_price_h5",
                    original_source_first_known_attested=False,
                    broker_execution_allowed=False,
                    promotion_authorized=False,
                )
            fold_audit.append(audit_record)

        def audit_status(record: dict | None, status: str, *, events: int = 0,
                         conditional: int = 0, baseline: int = 0) -> None:
            if record is not None:
                record.update(status=status, eligible_events=int(events),
                              conditional_samples=int(conditional),
                              baseline_samples=int(baseline))

        hist = close.loc[:t]
        if len(hist) < 300:
            audit_status(audit_record, "insufficient_history")
            continue
        # --- past-only pipeline ---
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            r = hist[assets].pct_change(fill_method=None).dropna(how="all")
        if factor_basis == "train_frozen":
            if not np.isfinite(r.to_numpy(dtype=float)).all():
                raise ValueError("frozen walk-forward nonfinite observed derived returns")
            from .fold_factors import fit_frozen_asof_fold
            try:
                frozen = fit_frozen_asof_fold(
                    r, decision_asof=pd.Timestamp(t), n_factors=n_factors,
                    label_horizon_sessions=horizon)
                # Logging is optional; factor source identity verification
                # in the new typed path MUST NOT depend on a logging sink.
                if audit_record is not None or event_response_family == "typed_car_h5":
                    identity = _frozen_fold_audit_identity(
                        frozen, r, decision_asof=pd.Timestamp(t), assets=assets,
                        n_factors=n_factors, horizon=horizon)
                    if audit_record is not None:
                        audit_record.update(identity)
            except (ValueError, np.linalg.LinAlgError) as exc:
                if event_response_family == "typed_car_h5":
                    audit_status(audit_record, "frozen_factor_inconclusive")
                    raise ValueError(
                        "hidden walk-forward frozen factor source unavailable; OOS cohort inconclusive"
                    ) from exc
                raise
            fac = frozen.scores
        else:
            fac, _, _ = extract_latent_factors(r.fillna(0.0), n_factors)
        try:
            betas = estimate_betas(r.fillna(0.0), fac)
            # Neutralize against the SAME complete K-factor basis used for
            # beta and event distances. Do not silently default to LF1.
            neutral = factor_neutral_returns(
                r.fillna(0.0), betas, fac, n_factors=n_factors)
        except (ValueError, np.linalg.LinAlgError) as exc:
            if event_response_family == "typed_car_h5":
                audit_status(audit_record, "typed_factor_source_inconclusive")
                raise ValueError(
                    "hidden walk-forward typed beta/residual source unavailable; OOS cohort inconclusive"
                ) from exc
            raise
        raw = detect_price_shocks(hist[assets], z_thresh=z_thresh,
                                  min_assets=min_assets)
        if news_db is not None:
            # Caller-supplied source clock is used exactly as observed; no
            # timezone inference or invented exchange-close instant.
            cutoff = pd.Timestamp(t)
            if cutoff.tzinfo is None:
                raise ValueError("news walk-forward requires timezone-aware news source clock")
            raw += events_from_newsdb(
                news_db, hist[assets], available_asof=cutoff.to_pydatetime())
        joint = None
        if event_response_family == "typed_car_h5":
            from .beta_ready_source import select_beta_ready_source_cohort
            from .joint_h5_eligibility import select_joint_mature_car_and_raw_h5
            beta_cohort = None
            try:
                beta_cohort = select_beta_ready_source_cohort(
                    raw, neutral, assets, decision_asof=pd.Timestamp(t))
                if audit_record is not None:
                    audit_record.update(
                        beta_ready_source_start=beta_cohort.beta_ready_start.isoformat(),
                        beta_ready_prefix_source_rows=beta_cohort.pre_beta_unobserved_rows,
                        excluded_pre_beta_shocks=beta_cohort.pre_beta_excluded_events,
                        retained_post_beta_shocks=beta_cohort.retained_event_count,
                        beta_ready_source_family="all_assets_complete_residual_prefix_v1",
                    )
                joint = select_joint_mature_car_and_raw_h5(
                    beta_cohort.raw_events, neutral, fac, hist[assets], assets,
                    target=target, decision_asof=pd.Timestamp(t))
            except ValueError as exc:
                audit_status(audit_record, "typed_joint_source_inconclusive")
                raise ValueError(
                    "hidden walk-forward typed event source unavailable; OOS cohort inconclusive"
                ) from exc
            evs = joint.event_records
            if audit_record is not None:
                audit_record.update(
                    event_response_schema=joint.event_response_schema,
                    density_label_schema=joint.density_label_schema,
                    jointly_source_mature_events=len(evs),
                )
        else:
            # Preserve the historical, unverified legacy semantics verbatim.
            evs = make_events(raw, neutral, fac)
            # An event's 5d response includes its event session itself.
            # Maturity is determined by the supplied ordered SESSION INDEX,
            # not by elapsed calendar days or an imagined exchange close.
            observed = hist.index
            evs = [
                e for e in evs
                if (observed.get_indexer([e.date])[0] >= 0
                    and observed.get_indexer([e.date])[0] + 5 <= len(observed)
                    and complete_response(e, assets, horizon="5d"))
            ]
        if len(evs) < min_events:
            audit_status(audit_record, "insufficient_mature_events", events=len(evs))
            continue
        if event_response_family == "typed_car_h5" and t not in fac.index:
            audit_status(audit_record, "typed_factor_source_inconclusive", events=len(evs))
            raise ValueError("typed CAR walk-forward requires exact decision factor source")
        fstate = fac.loc[t] if t in fac.index else fac.iloc[-1]
        try:
            if event_response_family == "typed_car_h5":
                syn = synthetic_event(
                    fstate, evs, assets, horizon="5d", top_k=12,
                    response_family="typed_car_h5",
                    source_sessions=neutral.index, decision_asof=pd.Timestamp(t))
            else:
                syn = synthetic_event(fstate, evs, assets, horizon="5d",
                                      top_k=12)
        except ValueError as exc:
            audit_status(audit_record, "synthetic_analog_inconclusive", events=len(evs))
            # An attempted historical fold with no identifiable analog is
            # inconclusive; silently discarding only these difficult folds
            # would bias candidate-versus-baseline evaluation toward winners.
            raise ValueError(
                "hidden walk-forward synthetic analog unavailable; OOS cohort inconclusive"
            ) from exc
        if event_response_family == "typed_car_h5":
            from .typed_raw_h5_cohort import build_typed_raw_h5_kde_cohort
            try:
                cohort = build_typed_raw_h5_kde_cohort(
                    joint, syn, hist[assets], assets, target,
                    decision_asof=pd.Timestamp(t),
                    baseline_start_at=beta_cohort.beta_ready_start)
            except ValueError as exc:
                audit_status(audit_record, "typed_raw_price_source_inconclusive", events=len(evs))
                raise ValueError(
                    "hidden walk-forward typed raw-price KDE source unavailable; OOS cohort inconclusive"
                ) from exc
            # Both candidate and baseline are the SAME historical *raw-price*
            # H5 grid. The numeric arithmetic CAR is NEVER read by KDE.
            fwd = cohort.baseline_h5
            w = cohort.conditional_h5_weights
            mask = cohort.conditional_mask
            if audit_record is not None:
                audit_record.update(
                    conditional_source_schema=cohort.density_label_schema,
                    baseline_source_schema=cohort.density_label_schema,
                    density_support_status=cohort.density_support_status,
                )
        else:
            # Original legacy path retained byte-for-byte for compatibility.
            fwd = _forward_returns(hist[target], horizon).dropna()
            # Map contributor weights onto dates via the legacy dictionary.
            wmap = {}
            for _, row in syn["contributors"].iterrows():
                e = next(e for e in evs if e.event_id == row["event_id"])
                wmap[e.date] = wmap.get(e.date, 0.0) + row["weight"]
            w = pd.Series(wmap).reindex(fwd.index).fillna(0.0)
            # Spread each event's weight over its forward window (soft).
            w = w.rolling(horizon, min_periods=1).mean()
            mask = (w > 0) & fwd.notna()
        conditional_samples = int(mask.sum())
        baseline_samples = int(fwd.notna().sum())
        if conditional_samples < 30 or baseline_samples < 100:
            audit_status(audit_record, "insufficient_density_support", events=len(evs),
                         conditional=conditional_samples, baseline=baseline_samples)
            continue
        try:
            kde_c = gaussian_kde(fwd[mask].values,
                                 weights=w[mask].values)
            kde_u = gaussian_kde(fwd.values)
        except (ValueError, np.linalg.LinAlgError) as exc:
            audit_status(audit_record, "kde_fit_inconclusive", events=len(evs),
                         conditional=conditional_samples, baseline=baseline_samples)
            # A singular/unsupported density fit makes this OOS cohort
            # inconclusive. Skipping only failed scored folds would bias
            # the measured candidate-vs-baseline likelihood comparison.
            raise ValueError(
                "hidden walk-forward kernel fit unavailable; OOS cohort inconclusive"
                f" (fold={t.isoformat()})"
            ) from exc
        realized = float(_forward_returns(close[target], horizon).loc[t])
        if not np.isfinite(realized):
            # An observed missing label is not a successful unscored fold.
            audit_status(audit_record, "realized_label_unavailable", events=len(evs),
                         conditional=conditional_samples, baseline=baseline_samples)
            continue
        p_cond = float(kde_c(realized)[0])
        p_uncond = float(kde_u(realized)[0])
        # A broken density estimate must not be clamped to artificial
        # positive predictive evidence or quietly enter an OOS log score.
        # Zero is allowed: it is an estimated density below the floor.
        if (not np.isfinite((p_cond, p_uncond)).all()
                or p_cond < 0 or p_uncond < 0):
            audit_status(audit_record, "kde_density_inconclusive", events=len(evs),
                         conditional=conditional_samples, baseline=baseline_samples)
            raise ValueError("hidden walk-forward requires finite nonnegative kernel densities")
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
        audit_status(audit_record, "scored", events=len(evs),
                     conditional=conditional_samples, baseline=baseline_samples)
    # When maturity filtering excludes every event, keep an explicitly
    # typed empty OOS cohort. A bare DataFrame() lacks the date/score
    # contract and would crash the downstream fail-closed INCONCLUSIVE
    # summary, even though "no eligible event" is a valid research result.
    df = pd.DataFrame(
        rows, columns=["date", "ll_cond", "ll_uncond",
                       "ll_gain", "n_events", "ess"])
    if df.empty:
        df["date"] = pd.DatetimeIndex([], tz=close.index.tz)
        df["ll_gain"] = pd.Series(dtype=float)
    else:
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
    # A positive ll_gain cannot be accepted as a sourced OOS log-score if
    # supplied component likelihoods contradict it. Preserve minimal legacy
    # input as INCONCLUSIVE, never as a modeled positive pattern. Local score
    # consistency is not evidence of first-known source custody or alpha.
    components = {"ll_cond", "ll_uncond", "n_events", "ess"}
    present = components.intersection(df.columns)
    if present and present != components:
        raise ValueError("hidden OOS summary requires complete score components")
    reconciled = bool(len(df) and present == components)
    if reconciled:
        if (any(getattr(df[col].dtype, "kind", "") not in "iuf"
                for col in ("ll_cond", "ll_uncond", "ess"))
                or not np.isfinite(df[["ll_cond", "ll_uncond"]].to_numpy(dtype=float)).all()):
            raise ValueError("hidden OOS summary requires finite source scores")
        if (getattr(df["n_events"].dtype, "kind", "") not in "iu"
                or not (df["n_events"].to_numpy(dtype=float) > 0).all()
                or not np.isfinite(df["ess"].to_numpy(dtype=float)).all()
                or not (df["ess"].to_numpy(dtype=float) > 0).all()):
            # ESS counts weighted forward-return observations; it may be
            # greater than the number of original events after rolling
            # their weights over multiple horizon bars. Do not bound by N.
            raise ValueError("hidden OOS summary requires finite positive event support")
        cond = df["ll_cond"].to_numpy(dtype=float)
        base = df["ll_uncond"].to_numpy(dtype=float)
        if not np.all(np.abs((cond - base) - measured) <= 0.00011):
            # All three logged components are rounded to four decimals
            # separately by the scorer: their arithmetic may differ 0.0001.
            raise ValueError("hidden OOS log gain cannot reconcile with component scores")
        if "cum_ll_gain" in df.columns and (
                getattr(df["cum_ll_gain"].dtype, "kind", "") not in "iuf"
                or not np.isfinite(df["cum_ll_gain"].to_numpy(dtype=float)).all()
                or not np.allclose(df["cum_ll_gain"].to_numpy(dtype=float),
                                   np.round(np.cumsum(measured), 4), rtol=0,
                                   atol=0.00001)):
            raise ValueError("hidden OOS cumulative log gain does not reconcile")
    elif "cum_ll_gain" in df.columns and not present and len(df):
        raise ValueError("hidden OOS summary requires complete score components")
    result = {
        "n_folds": len(measured),
        "score_components_reconciled": reconciled,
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
    if not reconciled:
        return {**result, "verdict": "INCONCLUSIVE (unreconciled score components)"}
    label = ("modeled positive pattern (unverified)"
             if mean > 0.02 else
             "modeled negative pattern (unverified)"
             if mean < -0.02 else
             "no clear modeled pattern")
    return {**result, "verdict": label}
