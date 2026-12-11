"""MVP: the full latent-event research loop in one call.

Pipeline: universe prices -> latent factors -> factor-neutral returns ->
event library (price shocks + news) -> peer groups -> news conflicts ->
synthetic event for today's state -> conditional distributions (KL) ->
bull/base/bear scenarios for the focus assets.

Output is distributions and conflicts, not point forecasts.
"""
from __future__ import annotations

from datetime import UTC, datetime
from math import isfinite

import numpy as np
import pandas as pd

from .universe import FOCUS_ASSETS, LATENT_UNIVERSE


def _safe_news_error_type(exc: Exception) -> str:
    name = type(exc).__name__
    return name if len(name) <= 80 and name.isascii() and name.isidentifier() else "Exception"


def run_mvp(close: pd.DataFrame | None = None,
            assets: list[str] | None = None,
            focus: tuple[str, ...] = FOCUS_ASSETS,
            news_events: list | None = None,
            n_factors: int = 5, horizon: int = 5,
            period: str = "5y") -> dict:
    from data_loader import NewsDB, default_db_path

    from .conflicts import asset_factor_betas, current_pressures, detect_conflicts
    from .distributions import conditional_distributions, scenario_mixture
    from .events import (
        build_event_matrix,
        complete_response,
        detect_price_shocks,
        events_from_newsdb,
        make_events,
    )
    from .factors import (
        economic_factor_returns,
        estimate_betas,
        extract_latent_factors,
        factor_neutral_returns,
    )
    from .groups import group_by_signature, group_coherence
    from .state_distance import (
        UnidentifiableAnalogStateError,
        _numeric_state,
        state_distances,
    )
    from .synthetic import contradictory_events, similar_events, synthetic_event

    if type(horizon) is not int or horizon not in (1, 5):
        raise ValueError(
            "hidden MVP requires versioned 1d or 5d matched response horizon")
    if close is None:
        from data_loader.market import fetch_prices_sequential
        tickers = assets or [t for t in LATENT_UNIVERSE if not t.startswith("^")]
        close = fetch_prices_sequential(tickers, period=period)["close"]
    # Integrate existing #213 complete observed-price ingress before PCA.
    # Only the first structural return NaN can be modeled as initial zero;
    # no missing market mark may become a synthetic calm trading session.
    from .source_preflight import validate_mvp_source
    assets = validate_mvp_source(
        close, assets=assets, focus=focus, n_factors=n_factors)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        rets = close[assets].pct_change(fill_method=None)
    # Positive, finite source marks do not guarantee finite *ratios*.
    # Preserve only the first structural NaN; refuse infinite/NaN derived
    # observations before a PCA fit can turn them into invented evidence.
    if not np.isfinite(rets.iloc[1:].to_numpy(dtype=float)).all():
        raise ValueError("hidden MVP nonfinite derived one-session returns")

    # 1. latent structure
    factors, _loadings, explained = extract_latent_factors(
        rets.fillna(0.0), n_factors)
    betas = estimate_betas(rets.fillna(0.0), factors)
    neutral = factor_neutral_returns(rets.fillna(0.0), betas, factors)

    # 2. event library
    raw = detect_price_shocks(close[assets])
    # A missing optional loader is NOT evidence that no news happened.
    # Keep an explicit source-status receipt while staying research-only.
    news_source_status = "explicit"
    news_source_error_type = None
    if news_events is None:
        news_source_status = "unavailable"
        db = None
        external_raw = None
        failure_type = None
        try:
            db = NewsDB(default_db_path())
            # Descriptive present-time model, not historical fold replay.
            external_raw = events_from_newsdb(
                db, close[assets], available_asof=datetime.now(UTC))
            if type(external_raw) is not list:
                raise TypeError("automatic news event loader must return a list")
        except Exception as exc:  # noqa: BLE001 - optional provider and teardown failures are sanitized
            failure_type = _safe_news_error_type(exc)
        finally:
            if db is not None:
                try:
                    db.close()
                except Exception as exc:  # noqa: BLE001 - optional provider and teardown failures are sanitized
                    if failure_type is None:
                        failure_type = _safe_news_error_type(exc)
        if failure_type is None:
            # Commit all or nothing: an incomplete read or failed close must
            # not leak partially available source rows into the event library.
            raw += external_raw
            news_source_status = "available"
        else:
            news_source_error_type = failure_type
    else:
        # External news metadata must be measured and typed at this ingress.
        # Converting to float first launders True, numeric text and attacker-
        # defined __float__ methods past make_events' stricter source checks.
        if type(news_events) is not list or len(news_events) > 10000:
            raise ValueError("explicit news events must be a bounded list")
        validated_news = []
        for e in news_events:
            reliability = getattr(e, "reliability", None)
            if (type(reliability) not in (int, float)
                    or not isfinite(reliability) or not 0 <= reliability <= 1):
                raise ValueError("invalid explicit news reliability")
            validated_news.append({
                "date": e.published_at, "label": e.headline[:80],
                "event_type": getattr(e.event_type, "value", e.event_type),
                "confidence": float(reliability), "source": "newsdb",
            })
        raw += validated_news
    original_events = make_events(raw, neutral, factors)
    # A recent event whose future return has NOT yet matured can remain
    # a raw investigation lead, but cannot become a peer response or
    # dominate today's synthetic analog as an invented zero.
    events = [e for e in original_events
              if complete_response(e, assets, horizon=f"{horizon}d")]
    n_incomplete = len(original_events) - len(events)

    # 3. peer groups by response signature
    # A zero-confidence response is not usable evidence for a peer signature,
    # even if its forward-return window matured. Exclude it *before* any
    # signature normalization or clustering (not after assigning groups).
    peer_events = []
    n_zero_peer_events = 0
    for e in events:
        confidence = getattr(e, "confidence", None)
        if (type(confidence) not in (int, float)
                or not isfinite(confidence) or not 0 <= confidence <= 1):
            raise ValueError("invalid synthetic event confidence")
        if confidence == 0:
            n_zero_peer_events += 1
        else:
            peer_events.append(e)
    mat = build_event_matrix(peer_events, assets, horizon=f"{horizon}d")
    if len(peer_events) >= 2:
        groups = group_by_signature(mat)
        coherence = group_coherence(mat, groups)
    else:
        # One labeled response cannot identify a cross-event response peer.
        groups = {}
        coherence = pd.DataFrame()

    # 4. conflicts from current news pressures
    econ = economic_factor_returns(close[assets])
    ab = asset_factor_betas(econ, rets, assets)
    pressures = current_pressures(news_events or [])
    conflicts = detect_conflicts(pressures, ab, assets) \
        if len(pressures) else pd.DataFrame()

    # 5. synthetic event for today's state
    current_state = factors.iloc[-1]
    # A response-mature event is not necessarily a comparable latent-state
    # analog. One historical event or a zero-variance factor scale cannot
    # estimate similarity; make that research outcome explicitly inconclusive.
    # #263: a zero-confidence event cannot provide an *independent* analog,
    # nor can it set the normalization/bandwidth of a positive-weight kernel.
    # Use the same strict finite factor identity as the source-level kernel.
    factor_names = list(current_state.index)
    if _numeric_state(current_state, factor_names) is None:
        raise ValueError("synthetic analog current state is not fully observed")
    positive = []
    n_zero_confidence = 0
    for e in events:
        if _numeric_state(e.factor_state, factor_names) is None:
            continue  # source state is not measured; not zero evidence
        confidence = getattr(e, "confidence", None)
        if (type(confidence) not in (int, float)
                or not isfinite(confidence) or not 0 <= confidence <= 1):
            raise ValueError("invalid synthetic event confidence")
        if confidence == 0:
            n_zero_confidence += 1
        else:
            positive.append(e)
    try:
        comparable = (state_distances(current_state, positive)
                      if len(positive) >= 2 else pd.Series(dtype=float))
    except UnidentifiableAnalogStateError:
        comparable = pd.Series(dtype=float)
    eligible_ids = {eid for eid, d in comparable.items() if isfinite(float(d))}
    analog_events = [e for e in positive if e.event_id in eligible_ids]
    syn = (synthetic_event(current_state, analog_events, assets,
                           horizon=f"{horizon}d")
           if len(analog_events) >= 2 else None)

    # 6. conditional distributions + scenarios for focus assets
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        fwd = close[list(focus)].pct_change(
            horizon, fill_method=None).shift(-horizon)
    # The last `horizon` rows are structurally unknown forward outcomes.
    # Every *observed* forward window must nevertheless be finite.
    if not np.isfinite(fwd.iloc[:-horizon].to_numpy(dtype=float)).all():
        raise ValueError("hidden MVP nonfinite derived forward returns")
    ew = None
    if syn is not None:
        wmap = {}
        for _, row in syn["contributors"].iterrows():
            e = next(e for e in analog_events if e.event_id == row["event_id"])
            wmap[e.date] = wmap.get(e.date, 0.0) + row["weight"]
        ew = pd.Series(wmap)
    kl_report = conditional_distributions(fwd, ew) if ew is not None \
        else pd.DataFrame()
    scenarios = {a: scenario_mixture(fwd[a], ew) for a in focus
                 if ew is not None and a in fwd}

    return {
        "n_events": len(events),
        "n_peer_source_events": len(peer_events),
        "n_zero_confidence_peer_events_excluded": n_zero_peer_events,
        "n_incomplete_response_events_excluded": n_incomplete,
        "n_uncomparable_state_events_excluded": len(events) - len(analog_events),
        "n_zero_confidence_events_excluded": n_zero_confidence,
        "n_positive_event_candidates": len(positive),
        "n_positive_comparable_analogs": len(analog_events),
        "historical_event_response_source_truth_attested": False,
        "broker_execution_allowed": False,
        "promotion_authorized": False,
        "n_news_events": sum(e.source == "newsdb" for e in events),
        "news_source_status": news_source_status,
        "news_source_error_type": news_source_error_type,
        "explained_variance": {k: round(float(v), 3)
                               for k, v in explained.items()},
        "groups": groups,
        "group_coherence": coherence,
        "pressures": pressures.round(3).to_dict() if len(pressures) else {},
        "conflicts": conflicts,
        "synthetic": syn,
        "similar_events": similar_events(current_state, analog_events)
        if len(analog_events) >= 2 else pd.DataFrame(),
        "contradictory": {a: contradictory_events(
            current_state, analog_events, a, horizon=f"{horizon}d")
            for a in focus} if len(analog_events) >= 2 else {},
        "kl_report": kl_report,
        "scenarios": scenarios,
    }


def print_mvp(res: dict):
    """Compact console readout of the MVP result."""
    print(f"events in library : {res['n_events']}")
    if "news_source_status" in res:
        print(f"news source status: {res['news_source_status']}")
        if res.get("news_source_error_type"):
            print(f"news source error : {res['news_source_error_type']}")
    print(f"explained variance: {res['explained_variance']}")
    print("\npeer groups (by response signature):")
    inv: dict[int, list] = {}
    for a, g in res["groups"].items():
        inv.setdefault(g, []).append(a)
    for g, ms in sorted(inv.items()):
        print(f"  group {g}: {', '.join(ms)}")
    if len(res["conflicts"]):
        print("\nconflicts (top):")
        for _, r in res["conflicts"].head(6).iterrows():
            flag = "CONFLICT " if r["conflict"] else "         "
            print(f"  {flag}{r['asset']}: net {r['net_pressure']:+.2f} "
                  f"(+{r['top_bullish']} {r['bullish_leg']:.2f} / "
                  f"-{r['top_bearish']} {r['bearish_leg']:.2f})")
    if res["synthetic"] is not None:
        s = res["synthetic"]
        print(f"\nsynthetic event: ESS={s['ess']:.1f}, sigma={s['sigma']:.2f}")
        print("top contributors:")
        print(s["contributors"].head(5).to_string(index=False))
    if len(res["kl_report"]):
        print("\nKL(conditional || unconditional) -- top movers:")
        print(res["kl_report"].head(8).to_string(index=False))
    for a, sc in res["scenarios"].items():
        print(f"\n{a} scenarios:")
        for x in sc["scenarios"]:
            print(f"  {x['label']:5s} p={x['probability']:.2f} "
                  f"mean {x['mean_return']:+.2%}")
