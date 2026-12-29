"""Daily event loop: portfolio snapshot + market update + morning briefing.

Runs every weekday morning (cron, 8:00 AM ET). Each run:

1. loads the manual holdings file and prices it at the latest close;
2. builds the 10-factor market state over the holdings + core universe;
3. runs the Bayesian update (implied prior vs posterior -> edge_z,
   repricing probability) and reads the current regime;
4. measures portfolio risk on the holdings-mix proxy (VaR/ES/drawdown);
5. sweeps events (recent shocks, energy-shock watch);
6. writes a dated briefing to briefings/ in your portfolio folder and returns a compact
   dict for chat delivery.

Every section is guarded: a failing data source is reported in the
briefing, never silently dropped.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import default_db_path as default_news_db
from data_loader import top_news_events
from data_loader.market import fetch_fred as fetch_macro
from data_loader.market import fetch_offhours
from data_loader.market import fetch_prices_sequential as fetch_prices
from data_loader.provenance_lineage import (
    ProvenanceEnvelope,
    check_sources_from_uses,
    summarize_lineage,
)
from rfa.portfolio_files import portfolio_file

from ..bayes.investigate.store import Store
from ..bayes.ledger import PredictionLedger
from ..bayes.mispricing import mispricing_report, repricing_probability
from ..core.config import UNIVERSE
from ..core.events import detect_energy_shock
from ..core.state import attach_news_sentiment, attach_offhours, build_state_from_frames
from ..core.strategies import strategy_quarterly_accelerator
from ..research.registry import Registry
from ..research.risk import risk_report
from ..research.target_mix import outside_band, target_bounds
from .portfolio import (
    load_holdings,
    load_portfolio_yaml,
    net_worth_summary,
    portfolio_returns,
    render_net_worth,
    snapshot,
    ticker_weights,
)

NEWS_DB_PATH = default_news_db()
CORE_TICKERS = list(UNIVERSE) + ["BZ=F", "^VIX"]  # Brent + VIX for the watches


_PROVENANCE_RECEIPT_FIELDS = {
    "provider",
    "source_id",
    "source_version",
    "instrument",
    "retrieved_at",
    "event_time",
    "frequency",
    "license_id",
    "license_terms_sha256",
    "redistribution_allowed",
    "attribution_required",
    "receipt_sha256",
    "source_receipt_sha256",
    "use_receipt_sha256",
}


def _summarize_data_provenance(provenance: dict) -> dict:
    """Expose bounded source identities and canonical digests, never raw payloads."""
    if not isinstance(provenance, dict):
        provenance = {}

    def receipt_summary(receipt):
        if not isinstance(receipt, dict):
            return {}
        return {
            key: value
            for key, value in receipt.items()
            if key in _PROVENANCE_RECEIPT_FIELDS
            and type(value) in (str, bool, int, float)
        }

    def use_summary(receipts):
        if not isinstance(receipts, list):
            receipts = []
        safe_receipts = [
            {
                key: value
                for key, value in receipt.items()
                if (
                    key in _PROVENANCE_RECEIPT_FIELDS
                    or key in {
                        "series_id",
                        "observation_id",
                        "revision_id",
                        "availability_basis",
                        "release_time",
                        "source_published_at",
                        "first_available_at",
                        "ingested_at",
                        "decision_asof",
                        "asof",
                        "content_sha256",
                    }
                )
                and type(value) in (str, bool, int, float)
            }
            for receipt in receipts
            if isinstance(receipt, dict)
        ]
        if not safe_receipts:
            return {"count": 0, "sha256": None, "sources": []}
        encoded = json.dumps(
            safe_receipts, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        source_pairs = sorted(
            {
                (
                    receipt.get("source_id") or receipt.get("provider"),
                    receipt.get("source_version") or "",
                )
                for receipt in safe_receipts
                if receipt.get("source_id") or receipt.get("provider")
            }
        )
        return {
            "count": len(safe_receipts),
            "sha256": hashlib.sha256(encoded).hexdigest(),
            "sources": [
                {"source_id": source_id, "source_version": version or None}
                for source_id, version in source_pairs
            ],
        }

    price_uses = use_summary(provenance.get("price_source_use_receipts"))
    macro_uses = use_summary(provenance.get("macro_source_use_receipts"))
    return {
        "price": {
            "point_in_time_status": provenance.get("price_point_in_time_status"),
            "source_receipt": receipt_summary(provenance.get("price_source_receipt")),
            "use_receipt_count": price_uses["count"],
            "use_receipts_sha256": price_uses["sha256"],
            "sources": price_uses["sources"],
        },
        "macro": {
            "availability_policy": provenance.get("macro_availability_policy"),
            "point_in_time_attested": bool(
                provenance.get("macro_point_in_time_attested", False)
            ),
            "source_receipt": receipt_summary(provenance.get("macro_source_receipt")),
            "use_receipt_count": macro_uses["count"],
            "use_receipts_sha256": macro_uses["sha256"],
            "sources": macro_uses["sources"],
        },
        # Issue #33: a provenance envelope carried on MarketState is
        # re-verified here and exposed only as bounded identities and digests.
        "lineage": summarize_lineage(provenance.get("lineage")),
        "lineage_error": provenance.get("lineage_error"),
    }


def _safe(section: str, fn, errors: list):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 - briefing must survive
        errors.append(f"{section}: {type(e).__name__}: {e}")
        return None


def _attach_offhours(state):
    """Wire the 24/7 PAXG weekend-fear gauge into the daily state.

    Without this, the inflation evidence channel ("weekend gold fear")
    and the repricing offhours check read a factor that never exists in
    the daily loop -- it was only ever attached by the CLI (wiring gap
    found 2026-10-23). Fetches 1y of PAXG so the gauge's 52-week z-score
    has enough weekends to be defined (the 3mo default gives ~13).
    """
    oh = fetch_offhours(["PAXG-USD"], period="1y")
    close = oh.get("close") if oh else None
    if close is None or "PAXG-USD" not in close.columns:
        return state
    return attach_offhours(state, close["PAXG-USD"])


def _record_portfolio_forecast(state, snap, day, regime):
    """21d regime-mixture forecast of the CURRENT book -> ledger.

    The forecast object from the agreed build sequence (ledger -> PIT
    macro -> gates -> forecast): quantiles + weights are stored daily
    and scored later by ledger.score_portfolio_forecasts (PIT, approx
    CRPS, 5% VaR coverage). Research only -- nothing trades on it.
    """
    from ..research.winloss import (
        build_pools,
        forward_regime_probs,
        portfolio_returns_from,
        simulate_asset_returns,
        transition_matrix,
    )

    labels = strategy_quarterly_accelerator(state)["_state"]
    asof = state.close.index[-1]
    pools = build_pools(state.close, labels, asof, horizon=21)
    a_mat = transition_matrix(labels.loc[:asof])
    probs = forward_regime_probs(labels.iloc[-1], a_mat, 21)
    samples = simulate_asset_returns(pools, probs, n_sim=4000, seed=7)
    weights = ticker_weights(snap["positions"])
    port = portfolio_returns_from(
        samples, list(state.close.columns), weights, rf_period=CASH_MONTHLY_YIELD
    )
    with PredictionLedger() as ledger:
        # The interest goes in too, so scoring credits cash with what the forecast counted.
        ledger.record_portfolio_forecast(
            day, weights, port, regime=regime, horizon=21, cash_return=CASH_MONTHLY_YIELD
        )


# -- allocation proposal (research): CVaR optimizer over vol-scaled
# scenarios, the example book vs its tail-optimal counterpart.
# Assumptions are explicit and conservative: mu = the cash yield for
# EVERY asset (no return tilt -- no signal has passed the promotion
# gate), per-asset trading costs, position caps, and a placeholder
# ES budget until the operator sets a risk budget. With target_weights and
# target_band in portfolio.yaml, the proposal goes back to that mix when a
# weight drifts outside its band; the mix then replaces the position caps.
# target_pull (a yearly return, optional) makes it go back toward the mix rather than
# to whichever corner of the bands the solver reaches first (docs/TAX_AND_COSTS.md).
CASH_MONTHLY_YIELD = 0.0033  # ~4%/yr high-yield cash
ES_BUDGET_MONTHLY = 0.04  # placeholder -- operator input pending
_PROPOSAL_COSTS = {"IAU": 0.0005, "GLD": 0.0005, "BTC-USD": 0.0100}
_PROPOSAL_CAPS = {"IAU": 0.60, "GLD": 0.60, "BTC-USD": 0.15}
_PROPOSAL_STRESS = {"IAU": -0.12, "GLD": -0.12, "BTC-USD": -0.35}
_NO_TRADE_BAND = 0.02  # turnover below this: no proposal


def _scenario_matrix(
    close: pd.DataFrame, assets: list[str], seed: int = 3
) -> np.ndarray:
    """Monthly (21d) forward-return scenarios: overlapping historical
    21d log-returns standardized by the vol in place at each window's
    start, rescaled by today's trailing vol (joint rows -- cross-asset
    dependence preserved), plus a 5% joint-stress overlay. Rows =
    scenarios, columns = assets + CASH (0)."""
    logret = np.log(close[assets]).diff()
    fwd = logret.rolling(21).sum()
    vol_start = logret.rolling(21).std().shift(21) * np.sqrt(21)
    std = (fwd / vol_start).dropna()
    cur = logret.rolling(21).std().iloc[-1] * np.sqrt(21)
    scen = np.expm1((std * cur).values)
    n_stress = max(1, int(0.05 * len(scen)))
    stress = np.tile(
        np.array([_PROPOSAL_STRESS.get(a, -0.25) for a in assets]), (n_stress, 1)
    )
    scen = np.vstack([scen, stress])
    return np.hstack([scen, np.zeros((len(scen), 1))])


def _es95(port: np.ndarray) -> float:
    q = np.quantile(port, 0.05)
    tail = port[port <= q]
    return float(tail.mean()) if len(tail) else float(q)


def _target_tickers(pf_yaml: dict | None) -> list[str]:
    """Tickers of the target mix; its values are checked where they are used."""
    target = (pf_yaml or {}).get("target_weights")
    return [str(t).strip().upper() for t in target] if isinstance(target, dict) else []


def _checked_pull(value: object) -> float:
    """target_pull from portfolio.yaml: a yearly rate above 0 and at most 1."""
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or not 0 < value <= 1
    ):
        raise ValueError(
            f"target_pull must be a number above 0 and at most 1, not {value!r}"
        )
    return float(value)


def _allocation_proposal(close: pd.DataFrame, snap: dict, pf_yaml: dict | None) -> dict:
    from ..research.allocator import cvar_allocate

    wmap = ticker_weights(snap["positions"])
    target = (pf_yaml or {}).get("target_weights")
    target_pull = None
    if (pf_yaml or {}).get("target_pull") is not None and target is None:
        raise ValueError("target_pull needs target_weights in portfolio.yaml")
    if target is not None and (pf_yaml or {}).get("target_pull") is not None:
        target_pull = _checked_pull(pf_yaml["target_pull"])
    assets = [
        t
        for t in dict.fromkeys([*wmap, *_target_tickers(pf_yaml)])
        if t != "CASH" and t in close.columns
    ]
    universe = assets + ["CASH"]
    w_cur = np.array([wmap.get(a, 0.0) for a in universe])
    R = _scenario_matrix(close, assets)
    mu = np.full(len(universe), CASH_MONTHLY_YIELD)
    costs = np.array(
        [_PROPOSAL_COSTS.get(a, 0.002) if a != "CASH" else 0.0 for a in universe]
    )
    caps = np.array(
        [_PROPOSAL_CAPS.get(a, 0.60) if a != "CASH" else 1.0 for a in universe]
    )
    floors, off_target, pull = np.zeros(len(universe)), False, {}
    if target is not None:
        low, high = target_bounds(universe, target, pf_yaml.get("target_band"))
        floors, caps = np.array(low), np.array(high)
        off_target = outside_band(w_cur.tolist(), low, high)
        if target_pull is not None:
            mix = {str(k).strip().upper(): v for k, v in target.items()}
            pull = {
                "target": [float(mix[a]) for a in universe],
                "target_band": float(pf_yaml["target_band"]),
                # mu here is monthly, so the yearly pull is too
                "target_pull": target_pull / 12,
            }
    sol = cvar_allocate(
        R, mu, w_cur, costs, es_budget=ES_BUDGET_MONTHLY, w_max=caps, w_min=floors, **pull
    )
    if sol is None:
        return {
            "feasible": False,
            "note": "CVaR LP infeasible under the ES budget and the "
            + ("target mix" if target is not None else "caps")
            + " with these scenarios",
        }
    w_prop = sol["w"]
    port_cur, port_prop = R @ w_cur, R @ w_prop
    exp_cur = float(mu @ w_cur)
    exp_prop_net = float(mu @ w_prop - costs @ np.abs(w_prop - w_cur))
    turnover = float(np.abs(w_prop - w_cur).sum())
    # The yaml carries the mortgage under liabilities[0], not a top-level
    # "mortgage" key (the old lookup always missed, so the briefing kept
    # reporting the rate as TBD even once it was filled in).
    liabs = (pf_yaml or {}).get("liabilities") or []
    arm = liabs[0] if liabs else ((pf_yaml or {}).get("mortgage") or {})
    try:
        arm_rate = float(arm.get("rate_pct"))
    except (TypeError, ValueError):
        arm_rate = None
    try:
        arm_bal = float(arm.get("balance"))
    except (TypeError, ValueError):
        arm_bal = None
    es_cur = _es95(port_cur)
    cur_breaches = es_cur < -ES_BUDGET_MONTHLY - 1e-9
    # The LP already maximizes net expected return over the feasible
    # set, so a feasible current book can never be beaten on the net
    # check; the check only binds when the current book BREACHES the
    # budget -- exactly when a compliance-restoring proposal should act --
    # or is outside the target mix.
    act = bool(
        turnover > _NO_TRADE_BAND
        and _es95(port_prop) >= -ES_BUDGET_MONTHLY - 1e-9
        and (cur_breaches or off_target or exp_prop_net >= exp_cur - 1e-9)
    )
    return {
        "feasible": True,
        "assets": universe,
        "w_current": w_cur,
        "w_proposed": w_prop,
        "turnover": turnover,
        "es_current": es_cur,
        "es_proposed": _es95(port_prop),
        "exp_current": exp_cur,
        "exp_proposed_net": exp_prop_net,
        "es_budget": ES_BUDGET_MONTHLY,
        "current_breaches_budget": bool(cur_breaches),
        "target_mix_set": target is not None,
        "outside_target_mix": off_target,
        "act": act,
        "arm_rate_missing": arm_rate is None,
        "arm_rate_pct": arm_rate,
        "arm_balance": arm_bal,
        "arm_fixed_until": arm.get("fixed_until"),
    }


def _live_feature_names(research_root: str | Path) -> list[str]:
    """Read live candidates against the current human-review store state."""
    store = Store()
    try:
        return [c.name for c in Registry(research_root).promoted_features(store)]
    finally:
        store.close()


def run_daily(
    holdings_path: str | Path | None = None,
    briefing_dir: str | Path | None = None,
    research_root: str | Path = "research",
    period: str = "2y",
) -> dict:
    errors: list[str] = []
    day = datetime.now(UTC).strftime("%Y-%m-%d")
    if briefing_dir is None:
        briefing_dir = portfolio_file("briefings")

    holdings = _safe("holdings", lambda: load_holdings(holdings_path), errors)
    if holdings is None:
        raise RuntimeError(f"cannot run daily loop: {errors[-1]}")

    pf_yaml = _safe("portfolio_file", load_portfolio_yaml, errors)
    tickers = sorted(
        (set(holdings["ticker"]) | set(CORE_TICKERS) | set(_target_tickers(pf_yaml)))
        - {"CASH"}
    )
    frames = _safe("prices", lambda: fetch_prices(tickers, period=period), errors)
    if frames is None:
        raise RuntimeError(f"price fetch failed: {errors[-1]}")
    close, volume = frames["close"], frames.get("volume")

    snap = _safe("snapshot", lambda: snapshot(holdings, close), errors)
    net_worth = _safe(
        "net_worth",
        lambda: (
            net_worth_summary(
                pf_yaml,
                liquid_market_value=(
                    snap["summary"]["total_market_value"] if snap else None
                ),
            )
            if pf_yaml
            else None
        ),
        errors,
    )
    macro_df = _safe("fred_macro", fetch_macro, errors)
    # Live provider snapshots may have only local retrieval receipts, not
    # historical vendor-vintage evidence. Preserve current-state reporting in
    # that case, while the state builder marks the data unattested and omits
    # unvintaged macro inputs. Synthetic/revisioned fixtures with complete
    # receipts continue through strict point-in-time validation.
    has_price_vintages = bool(close.attrs.get("source_vintage_records"))
    has_macro_vintages = (
        macro_df is None
        or macro_df.empty
        or bool(macro_df.attrs.get("source_vintage_records"))
    )
    require_point_in_time = has_price_vintages and has_macro_vintages
    state = _safe(
        "market_state",
        lambda: build_state_from_frames(
            close,
            volume,
            macro=macro_df,
            require_point_in_time=require_point_in_time,
        ),
        errors,
    )
    # Regime labels need macro inputs that actually reached the state through
    # source-vintage validation (vendor-attested or explicitly synthetic
    # local-first-observed). Unvintaged live macro is omitted by the state
    # builder, so the regime is then reported as degraded, not fabricated.
    macro_ok = bool(
        state is not None
        and not state.macro.empty
        and state.macro.notna().to_numpy().any()
    )
    if state is not None:
        # decoupled news DB -> Factor 4; missing/empty DB degrades gracefully
        state = (
            _safe(
                "news_sentiment",
                lambda: attach_news_sentiment(state, NEWS_DB_PATH),
                errors,
            )
            or state
        )
        # 24/7 PAXG weekend-fear gauge -> Factor 4 / repricing check
        state = _safe("offhours", lambda: _attach_offhours(state), errors) or state
    news_events = _safe(
        "news_events",
        lambda: top_news_events(NEWS_DB_PATH, since_days=7, min_severity=0.35, limit=8),
        errors,
    )
    mispr = _safe(
        "mispricing",
        lambda: mispricing_report(state) if state is not None else None,
        errors,
    )
    reprice_p = _safe(
        "repricing_probability",
        lambda: float(repricing_probability(state)) if state is not None else None,
        errors,
    )
    # the accelerator's labels are meaningless without macro inputs (in
    # price-only mode they degenerate to expansion/neutral); report None
    # -- shown as degraded in the briefing -- rather than a fabricated
    # "neutral" (quant-lead review N2, 2026-10-23)
    regime = _safe(
        "regime",
        lambda: (
            strategy_quarterly_accelerator(state)["_state"].iloc[-1]
            if state is not None and macro_ok
            else None
        ),
        errors,
    )
    if mispr is not None:
        # prediction ledger: persist today's claims so they can be scored
        # against realized implied reads later (calibration evidence)
        def record_daily_predictions() -> None:
            with PredictionLedger() as ledger:
                ledger.record(day, mispr, regime)

        _safe("ledger", record_daily_predictions, errors)
    if state is not None and snap is not None:
        # portfolio forecast object: 21d quantiles for the current book,
        # scored later for PIT / CRPS / VaR coverage (research only)
        _safe(
            "portfolio_forecast",
            lambda: _record_portfolio_forecast(state, snap, day, regime),
            errors,
        )
    port_rets = _safe(
        "portfolio_returns", lambda: portfolio_returns(close, holdings), errors
    )
    port_risk = _safe(
        "portfolio_risk",
        lambda: risk_report(port_rets) if port_rets is not None else None,
        errors,
    )
    proposal = _safe(
        "allocation_proposal",
        lambda: (
            _allocation_proposal(close, snap, pf_yaml) if snap is not None else None
        ),
        errors,
    )
    shocks = _safe(
        "shock_sweep",
        lambda: state.events.tail(5) if state is not None else None,
        errors,
    )
    energy = _safe(
        "energy_watch",
        lambda: (
            not detect_energy_shock(close["BZ=F"].pct_change().dropna().tail(5)).empty
            if "BZ=F" in close.columns
            else None
        ),
        errors,
    )
    live_features = _safe(
        "live_features",
        lambda: _live_feature_names(research_root),
        errors,
    )

    result = {
        "date": day,
        "asof": snap["summary"]["asof"] if snap else None,
        "holdings_summary": snap["summary"] if snap else None,
        "positions": (
            snap["positions"].to_dict("records")
            if snap and len(snap["positions"])
            else []
        ),
        "regime": regime,
        "repricing_probability": reprice_p,
        "top_mispricings": (
            mispr.head(5).to_dict("records") if mispr is not None and len(mispr) else []
        ),
        "portfolio_risk": port_risk,
        "proposal": proposal,
        "net_worth": net_worth,
        "energy_shock_watch": energy,
        "recent_shocks": (
            shocks.to_dict("records") if shocks is not None and len(shocks) else []
        ),
        "news_events": news_events if news_events else [],
        "live_features": live_features if live_features is not None else [],
        "data_provenance": _summarize_data_provenance(
            state.data_provenance if state is not None else {}
        ),
        "errors": errors,
    }
    md = render_briefing(result)
    outdir = Path(briefing_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Persist the complete receipt collection separately from the concise
    # Markdown summary. Every record is rehydrated and verified before it is
    # written, so a report digest never stands in for the receipt payload.
    from data_loader.source_vintage import source_use_receipt_from_record

    provenance = state.data_provenance if state is not None else {}
    price_receipts = provenance.get("price_source_use_receipt_records", [])
    macro_receipts = provenance.get("macro_source_use_receipt_records", [])
    price_uses = [source_use_receipt_from_record(r) for r in price_receipts]
    macro_uses = [source_use_receipt_from_record(r) for r in macro_receipts]
    lineage_record = _lineage_record(
        provenance.get("lineage"), {"prices": price_uses, "macro": macro_uses}
    )
    provenance_artifact = {
        "schema": "rfa/daily-source-provenance/1",
        "report_id": f"daily:{day}:{os.environ.get('GITHUB_RUN_ID', 'manual')}",
        "report_date": day,
        "run_id": os.environ.get("GITHUB_RUN_ID"),
        "commit_sha": os.environ.get("RFA_TESTED_SHA") or os.environ.get("GITHUB_SHA"),
        "price_source_use_receipts": price_receipts,
        "macro_source_use_receipts": macro_receipts,
        "summary": result["data_provenance"],
        "lineage": lineage_record,
    }
    provenance_bytes = json.dumps(
        provenance_artifact,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    provenance_artifact["artifact_sha256"] = hashlib.sha256(
        provenance_bytes
    ).hexdigest()
    provenance_path = outdir / f"{day}.provenance.json"
    provenance_path.write_text(
        json.dumps(
            provenance_artifact,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    result["provenance_artifact_path"] = str(provenance_path)
    result["provenance_artifact_sha256"] = provenance_artifact["artifact_sha256"]
    (outdir / f"{day}.md").write_text(md)
    result["briefing_path"] = str(outdir / f"{day}.md")
    result["briefing_markdown"] = md
    return result


def _lineage_record(raw, uses_by_dataset: dict) -> dict | None:
    """Full envelope for the run's provenance artifact, re-checked against the receipts.

    The envelope's grouped sources must re-derive exactly from the persisted
    source-use receipts; otherwise the artifact says so and carries no
    envelope to be mistaken for evidence.
    """
    if raw is None:
        return None
    try:
        envelope = ProvenanceEnvelope.model_validate(raw)
    except (ValueError, TypeError):
        return {"verified": False, "problems": ["envelope_does_not_verify"]}
    problems = check_sources_from_uses(
        envelope, {k: v for k, v in uses_by_dataset.items() if v}
    )
    if problems:
        return {"verified": False, "problems": problems}
    return {
        "verified": True,
        "lineage_sha256": envelope.lineage_sha256,
        "completeness_problems": envelope.completeness_problems(),
        "envelope": envelope.model_dump(mode="json"),
    }


def render_briefing(r: dict) -> str:
    L = [
        f"# Daily briefing — {r['date']}",
        f"_Data as of {r['asof']}; errors: {len(r['errors'])}_",
    ]
    if r["errors"]:
        L += ["", "## Data issues"] + [f"- {e}" for e in r["errors"]]

    provenance = r.get("data_provenance") or {}
    L += ["", "## Data provenance"]
    for label, key in (("Prices", "price"), ("Macro", "macro")):
        item = provenance.get(key) or {}
        receipt = item.get("source_receipt") or {}
        source = receipt.get("source_id") or receipt.get("provider")
        if not source and item.get("sources"):
            source = ", ".join(
                f"{entry['source_id']} v{entry['source_version'] or 'unknown'}"
                for entry in item["sources"]
            )
        if not source:
            source = "unknown"
        elif receipt.get("source_version"):
            source = f"{source} v{receipt['source_version']}"
        status = (
            item.get("point_in_time_status")
            or item.get("availability_policy")
            or "unattested"
        )
        if key == "macro":
            status = (
                f"{status}; PIT attested="
                f"{item.get('point_in_time_attested', False)}"
            )
        source_digest = (
            receipt.get("receipt_sha256")
            or receipt.get("source_receipt_sha256")
            or "none"
        )
        digest = item.get("use_receipts_sha256") or "none"
        L.append(
            f"- {label}: source **{source}**; PIT **{status}**; "
            f"source receipt SHA-256 **{source_digest}**; "
            f"use receipts {item.get('use_receipt_count', 0)}; "
            f"use-receipt SHA-256 **{digest}**"
        )
    lineage = provenance.get("lineage")
    if lineage:
        if not lineage.get("verified"):
            L.append("- Lineage: **failed verification**; not used as evidence")
        else:
            gaps = "complete" if lineage.get("complete") else "incomplete"
            L.append(
                f"- Lineage: {len(lineage.get('sources', []))} sources, "
                f"{len(lineage.get('transforms', []))} transforms; "
                f"validation **{lineage.get('validation')}**; provenance **{gaps}**; "
                f"lineage SHA-256 **{lineage.get('lineage_sha256')}**"
            )
    elif provenance.get("lineage_error"):
        L.append("- Lineage: **unavailable**; receipts could not form an envelope")

    s = r["holdings_summary"] or {}
    L += [
        "",
        "## Portfolio",
        (
            f"Value **${s.get('total_market_value', 0):,.0f}** "
            f"across {s.get('n_positions', 0)} positions; "
            f"unrealized **${s.get('total_unrealized', 0):+,.0f}** "
            f"({s.get('total_unrealized_pct', float('nan')):+.1%}). "
            f"Largest: {s.get('largest_position')} "
            f"({s.get('largest_weight', 0):.0%})."
        ),
    ]
    if s.get("missing_prices"):
        L.append(f"Missing prices: {', '.join(s['missing_prices'])}")
    for p in r["positions"]:
        pnl = (
            "n/a" if p["unrealized"] != p["unrealized"] else f"${p['unrealized']:+,.0f}"
        )
        pnlp = (
            "n/a"
            if p["unrealized_pct"] != p["unrealized_pct"]
            else f"{p['unrealized_pct']:+.1%}"
        )
        L.append(
            f"- {p['ticker']}: {p['quantity']:g} @ ${p['last_price']:,.2f} = "
            f"${p['market_value']:,.0f} ({p['weight']:.1%}), "
            f"P&L {pnl} ({pnlp})"
        )

    regime_txt = (
        r["regime"]
        if r["regime"]
        else "unknown — degraded (macro unavailable; price-only "
        "regime labels are not meaningful)"
    )
    rp = r["repricing_probability"]
    rp_txt = f"{rp:.2f}" if rp is not None else "n/a"
    L += [
        "",
        "## Market",
        f"Regime: **{regime_txt}**; repricing probability: **{rp_txt}**.",
    ]
    if r["top_mispricings"]:
        n_assume = len(r["top_mispricings"])
        extra = (
            " _(price-only mode: inflation/credit/growth need FRED_API_KEY)_"
            if n_assume == 1 and r["top_mispricings"][0]["assumption"] == "vol"
            else ""
        )
        L.append(f"Top mispricings (by |bet score|):{extra}")
        for m in r["top_mispricings"]:
            L.append(
                f"- {m['label']}: implied {m['implied']} vs posterior "
                f"{m['posterior']} (edge_z {m['edge_z']:+.2f}, "
                f"repricing p {m['repricing_p']:.2f}, "
                f"bet {m['bet_score']:+.2f})"
            )

    pr = r["portfolio_risk"] or {}
    if pr:
        L += [
            "",
            "## Portfolio risk (holdings-mix proxy)",
            (
                f"VaR95 {pr['var95_daily']:.2%}/day, ES95 {pr['es95_daily']:.2%}/day; "
                f"max drawdown {pr['max_drawdown']:.2%}; "
                f"ann. vol {pr['volatility']:.2%}, Sharpe {pr['sharpe']:.2f}."
            ),
        ]

    prop = r.get("proposal")
    if prop and prop.get("feasible"):
        L += [
            "",
            "## Allocation proposal (research — not a trade)",
            (
                "CVaR optimizer on vol-scaled monthly scenarios; "
                f"ES95 budget {prop['es_budget']:.0%}; μ = cash yield for "
                "every asset (no return tilt — no signal has passed the "
                "promotion gate)."
            ),
        ]
        for a, wc, wp in zip(prop["assets"], prop["w_current"], prop["w_proposed"]):
            if abs(wp - wc) > 0.001 or wc > 0.001:
                L.append(f"  - {a}: {wc:.1%} → {wp:.1%}")
        L.append(
            f"Current book: E[21d] {prop['exp_current']:+.2%}, "
            f"ES95 {prop['es_current']:.2%}. Proposed: "
            f"E[net of costs] {prop['exp_proposed_net']:+.2%}, "
            f"ES95 {prop['es_proposed']:.2%}, "
            f"turnover {prop['turnover']:.1%}."
        )
        if prop.get("current_breaches_budget"):
            L.append(
                f"The current book BREACHES the "
                f"{prop['es_budget']:.0%} ES budget on these "
                "scenarios (which include a 5% joint-stress "
                "overlay); the proposal restores compliance."
            )
        if prop.get("outside_target_mix"):
            L.append("The current book is outside the target mix; the proposal returns to it.")
        elif not prop.get("target_mix_set"):
            L.append(
                "No target mix is set (target_weights and target_band in portfolio.yaml), "
                "so nothing pulls the book toward a long-term plan."
            )
        L.append(
            "Verdict: "
            + (
                "**PROPOSE** the reallocation above."
                if prop["act"]
                else "no change — inside the no-trade band, or the proposal does "
                "not clear the net-return/ES checks."
            )
        )
        if prop.get("arm_rate_missing"):
            L.append(
                "Note: the mortgage rate is still TBD in "
                "portfolio.yaml — at ~$8k/yr per point on the ARM, "
                "the liability comparison dwarfs this proposal; "
                "fill it in to make the hurdle real."
            )
        elif prop.get("arm_rate_pct") is not None and prop.get("arm_balance"):
            ann = prop["arm_balance"] * prop["arm_rate_pct"] / 100.0
            per_pt = prop["arm_balance"] * 0.01
            reset = prop.get("arm_fixed_until")
            reset_txt = f", resets {reset}" if reset not in (None, "TBD") else ""
            L.append(
                f"Note: mortgage ARM at {prop['arm_rate_pct']:.2f}%"
                f"{reset_txt} — ~${ann:,.0f}/yr interest on the "
                f"current balance, ~${per_pt:,.0f}/yr per point of "
                f"reset move. The liability side dwarfs this "
                f"proposal's cost; the hurdle is real."
            )
    elif prop:
        L += [
            "",
            "## Allocation proposal (research — not a trade)",
            f"Optimizer infeasible today: {prop.get('note', '')}",
        ]

    if r.get("net_worth"):
        L += [""] + render_net_worth(r["net_worth"])

    L += ["", "## Events"]
    L.append(
        f"Energy-shock watch (Brent): "
        f"{'TRIGGERED' if r['energy_shock_watch'] else 'quiet'}."
    )
    ne = r.get("news_events") or []
    if ne:
        L.append("Top news events, last 7d (agent-fed, severity >= 0.35):")
        for e in ne:
            arrow = (
                "▲"
                if e["sentiment"] > 0.15
                else ("▼" if e["sentiment"] < -0.15 else "—")
            )
            L.append(
                f"- {arrow} [{e['published_at']}] {e['headline']} "
                f"({e['source']}, {e['event_type']}, "
                f"severity {e['severity']:.2f})"
            )
    else:
        L.append("News events: _(no agent-fed events in the news DB yet)_")

    lf = r["live_features"]
    L += ["", f"## Live feature set ({len(lf)} promoted)"]
    L += [f"- {name}" for name in lf] or ["- (none yet — sandbox is empty)"]
    L.append("")
    L.append(
        "_Nothing here trades. New ideas clear the research sandbox "
        "and your approval before touching the portfolio._"
    )
    return "\n".join(L)


if __name__ == "__main__":
    out = run_daily()
    print(out["briefing_markdown"])
    print("\n[briefing saved to", out["briefing_path"], "]")
