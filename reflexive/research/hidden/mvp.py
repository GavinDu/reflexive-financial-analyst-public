"""MVP: the full latent-event research loop in one call.

Pipeline: universe prices -> latent factors -> factor-neutral returns ->
event library (price shocks + news) -> peer groups -> news conflicts ->
synthetic event for today's state -> conditional distributions (KL) ->
bull/base/bear scenarios for the focus assets.

Output is distributions and conflicts, not point forecasts.
"""
from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd

from .universe import LATENT_UNIVERSE, FOCUS_ASSETS


def _attempt_news_operation(operation):
    """Capture only bounded error-class metadata at the optional source boundary."""
    try:
        return operation(), None
    except Exception as exc:
        name = type(exc).__name__
        safe_name = (name if len(name) <= 80 and name.isascii()
                     and name.isidentifier() else "Exception")
        return None, safe_name


def run_mvp(close: pd.DataFrame | None = None,
            assets: list[str] | None = None,
            focus: tuple[str, ...] = FOCUS_ASSETS,
            news_events: list | None = None,
            n_factors: int = 5, horizon: int = 5,
            period: str = "5y") -> dict:
    from .factors import (economic_factor_returns, estimate_betas,
                          extract_latent_factors, factor_neutral_returns)
    from .events import (build_event_matrix, detect_price_shocks,
                         events_from_newsdb, make_events)
    from .groups import group_by_signature, group_coherence
    from .conflicts import (asset_factor_betas, current_pressures,
                            detect_conflicts)
    from .synthetic import contradictory_events, similar_events, synthetic_event
    from .distributions import conditional_distributions, scenario_mixture
    from data_loader import NewsDB, default_db_path

    if close is None:
        from data_loader.market import fetch_prices_sequential
        tickers = assets or [t for t in LATENT_UNIVERSE if not t.startswith("^")]
        close = fetch_prices_sequential(tickers, period=period)["close"]
    assets = [c for c in (assets or list(close.columns)) if c in close.columns]
    rets = close[assets].pct_change()

    # 1. latent structure
    factors, loadings, explained = extract_latent_factors(
        rets.fillna(0.0), n_factors)
    betas = estimate_betas(rets.fillna(0.0), factors)
    neutral = factor_neutral_returns(rets.fillna(0.0), betas, factors)

    # 2. event library
    raw = detect_price_shocks(close[assets])
    news_source_status = "explicit"
    news_source_error_type = None
    if news_events is None:
        news_source_status = "unavailable"
        db, news_source_error_type = _attempt_news_operation(
            lambda: NewsDB(default_db_path()))
        if news_source_error_type is None:
            def fetch_news():
                # Descriptive present-time model, not historical fold replay.
                rows = events_from_newsdb(
                    db, close[assets], available_asof=datetime.now(UTC))
                if type(rows) is not list:
                    raise TypeError("automatic news event loader must return a list")
                return rows

            try:
                external_raw, read_error = _attempt_news_operation(fetch_news)
            finally:
                _, close_error = _attempt_news_operation(lambda: db.close())
            news_source_error_type = read_error or close_error
            if news_source_error_type is None:
                raw += external_raw
                news_source_status = "available"
    else:
        raw += [{"date": e.published_at, "label": e.headline[:80],
                 "event_type": getattr(e.event_type, "value", e.event_type),
                 "confidence": float(e.reliability), "source": "newsdb"}
                for e in news_events]
    events = make_events(raw, neutral, factors)

    # 3. peer groups by response signature
    mat = build_event_matrix(events, assets)
    groups = group_by_signature(mat)
    coherence = group_coherence(mat, groups)

    # 4. conflicts from current news pressures
    econ = economic_factor_returns(close[assets])
    ab = asset_factor_betas(econ, rets, assets)
    pressures = current_pressures(news_events or [])
    conflicts = detect_conflicts(pressures, ab, assets) \
        if len(pressures) else pd.DataFrame()

    # 5. synthetic event for today's state
    current_state = factors.iloc[-1]
    syn = synthetic_event(current_state, events, assets, horizon=f"{horizon}d") \
        if events else None

    # 6. conditional distributions + scenarios for focus assets
    fwd = close[list(focus)].pct_change(horizon).shift(-horizon)
    ew = None
    if syn is not None:
        wmap = {}
        for _, row in syn["contributors"].iterrows():
            e = next(e for e in events if e.event_id == row["event_id"])
            wmap[e.date] = wmap.get(e.date, 0.0) + row["weight"]
        ew = pd.Series(wmap)
    kl_report = conditional_distributions(fwd, ew) if ew is not None \
        else pd.DataFrame()
    scenarios = {a: scenario_mixture(fwd[a], ew) for a in focus
                 if ew is not None and a in fwd}

    return {
        "n_events": len(events),
        "n_news_events": sum(e.source == "newsdb" for e in events),
        "news_source_status": news_source_status,
        "news_source_error_type": news_source_error_type,
        "historical_event_response_source_truth_attested": False,
        "broker_execution_allowed": False,
        "promotion_authorized": False,
        "explained_variance": {k: round(float(v), 3)
                               for k, v in explained.items()},
        "groups": groups,
        "group_coherence": coherence,
        "pressures": pressures.round(3).to_dict() if len(pressures) else {},
        "conflicts": conflicts,
        "synthetic": syn,
        "similar_events": similar_events(current_state, events)
        if events else pd.DataFrame(),
        "contradictory": {a: contradictory_events(current_state, events, a)
                          for a in focus} if events else {},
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
