"""MarketState container and state builders."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from data_loader.macro_vintages import make_synthetic_macro_vintage_records
from data_loader.market import (
    align_macro_to_daily,
    align_to_trading_calendar,
    fetch_fred,
    fetch_prices,
)
from data_loader.provenance_lineage import (
    LineageError,
    ProvenanceEnvelope,
    ValidationStatus,
    sources_from_uses,
)
from data_loader.source_vintage import (
    make_synthetic_price_vintage_records,
    source_use_receipt_to_record,
    validate_price_vintage_panel,
)

from .config import UNIVERSE
from .events import shock_decay_study
from .factors import (
    factor_expectations,
    factor_financial_conditions,
    factor_fragility,
    factor_fundamentals,
    factor_liquidity,
    factor_positioning_flow,
    factor_trend,
    factor_valuation,
    factor_volatility,
)
from .gain import estimate_reflexive_gain


@dataclass
class MarketState:
    close: pd.DataFrame
    volume: pd.DataFrame | None = None
    ohlc: dict = field(default_factory=dict)
    macro: pd.DataFrame = field(default_factory=pd.DataFrame)
    factors: dict = field(default_factory=dict)
    gain: pd.DataFrame = field(default_factory=pd.DataFrame)
    events: pd.DataFrame = field(default_factory=pd.DataFrame)
    data_provenance: dict = field(default_factory=dict)


# Synthetic data (offline testing / demo when network is unavailable)


def make_synthetic_bars(
    tickers=None, years=10, seed=42, asof=None, *, equity_cent_grid=False
):
    """Generate deterministic OHLCV + macro panels for offline research.

    When ``asof`` is supplied, the business-day calendar is anchored to that
    date so clean-room executions produce identical timestamps. The default
    retains the historical rolling-calendar behavior for interactive demos.
    ``equity_cent_grid`` explicitly quantizes OHLC prices to USD cents for the
    native equity-engine fixture; it is not observed market data.
    Returns dict with 'close', 'volume', 'ohlc', and 'macro'.
    """
    if type(equity_cent_grid) is not bool:
        raise ValueError("equity_cent_grid must be a boolean")
    profile_enabled = os.getenv("RFA_E2E_PROFILE") == "1"
    profile_clock = perf_counter()

    def profile_mark(phase: str) -> None:
        nonlocal profile_clock
        if profile_enabled:
            now = perf_counter()
            print(
                f"RFA_PROFILE phase={phase} elapsed_seconds={now - profile_clock:.3f}",
                file=sys.stderr,
                flush=True,
            )
            profile_clock = now

    rng = np.random.default_rng(seed)
    tickers = tickers or ["SPY", "TLT", "GLD", "UUP", "HYG"]
    n = int(252 * years)
    end = pd.Timestamp.today().normalize() if asof is None else pd.Timestamp(asof)
    if end.tzinfo is not None:
        end = end.tz_convert("UTC").tz_localize(None)
    idx = pd.bdate_range(end=end.normalize(), periods=n)

    # regime process: 0 calm, 1 risk-on, 2 stress, 3 crisis
    regimes = np.zeros(n, dtype=int)
    for s, e, r in [
        (int(n * 0.30), int(n * 0.34), 3),
        (int(n * 0.62), int(n * 0.65), 2),
        (int(n * 0.80), int(n * 0.86), 1),
        (int(n * 0.90), int(n * 0.93), 2),
    ]:
        regimes[s:e] = r

    drift = {
        "SPY": 0.00035,
        "TLT": 0.00008,
        "GLD": 0.00018,
        "UUP": 0.0,
        "HYG": 0.00015,
        "BZ=F": 0.0001,
        "DX-Y.NYB": 0.0,
    }
    base_vol = {
        "SPY": 0.010,
        "TLT": 0.006,
        "GLD": 0.009,
        "UUP": 0.004,
        "HYG": 0.007,
        "BZ=F": 0.016,
        "DX-Y.NYB": 0.004,
    }
    vol_mult = {0: 1.0, 1: 0.8, 2: 1.8, 3: 3.2}
    shock_drift = {0: 0.0, 1: 0.0004, 2: -0.0012, 3: -0.004}

    closes, volumes, opens, highs, lows = {}, {}, {}, {}, {}
    for t in tickers:
        sig = np.array([base_vol.get(t, 0.008) * vol_mult[r] for r in regimes])
        eps = rng.standard_normal(n)
        for i in range(1, n):  # mild autocorrelation -> trends exist
            eps[i] = 0.06 * eps[i - 1] + np.sqrt(1 - 0.06**2) * eps[i]
        crisis_beta = {"SPY": 1.0, "HYG": 1.0, "BZ=F": 2.5}.get(t, -0.4)
        ret = (
            drift.get(t, 0.0001)
            + np.array([shock_drift[r] * crisis_beta for r in regimes])
            + sig * eps
        )
        px = 100 * np.exp(np.cumsum(ret))
        intr = sig * np.abs(rng.standard_normal(n)) * 0.9 + 0.0008
        o = px * (1 + rng.standard_normal(n) * intr * 0.3)
        h = np.maximum(o, px) * (1 + intr * 0.5)
        l = np.minimum(o, px) * (1 - intr * 0.5)
        if equity_cent_grid:
            px, o, h, l = (np.round(values, 2) for values in (px, o, h, l))
        closes[t] = px
        opens[t], highs[t], lows[t] = o, h, l
        base_v = {"SPY": 80e6, "TLT": 12e6, "GLD": 15e6, "UUP": 3e6, "HYG": 10e6}.get(
            t, 5e6
        )
        v = base_v * np.exp(0.5 * rng.standard_normal(n))
        v = v * (1 + 3.0 * np.clip(np.abs(ret) / (sig + 1e-9) - 2, 0, 4))
        volumes[t] = v

    close = pd.DataFrame(closes, index=idx)
    volume = pd.DataFrame(volumes, index=idx)
    ohlc = {
        "Open": pd.DataFrame(opens, index=idx),
        "High": pd.DataFrame(highs, index=idx),
        "Low": pd.DataFrame(lows, index=idx),
        "Close": close,
    }
    profile_mark("synthetic_price_panel_generation")

    # synthetic macro: stress index, spreads, yields, real-economy series
    stress = np.array([{0: -0.4, 1: -0.7, 2: 0.9, 3: 2.2}[r] for r in regimes], float)
    stress = stress + 0.15 * rng.standard_normal(n)
    macro = pd.DataFrame(
        {
            "NFCI": stress,
            "ANFCI": stress * 0.9,
            "STLFSI": stress,
            "BAMLH0A0HYM2": 3.5 + 1.2 * stress + 0.1 * rng.standard_normal(n),
            "BAMLC0A0CM": 1.1 + 0.35 * stress + 0.05 * rng.standard_normal(n),
            "DGS10": 4.0 - 0.5 * stress + 0.05 * rng.standard_normal(n),
            "DGS2": 2.8 - 0.2 * stress + 0.05 * rng.standard_normal(n),
            "T10YIE": 2.3 + 0.15 * stress + 0.03 * rng.standard_normal(n),
            "INDPRO": 100
            * np.exp(
                np.cumsum(
                    0.00012 + 0.0016 * rng.standard_normal(n) - 0.002 * (regimes >= 2)
                )
            ),
            "PAYEMS": 150
            + np.cumsum(0.02 - 0.15 * (regimes >= 2) + 0.02 * rng.standard_normal(n)),
            "CPIAUCSL": 300
            * np.exp(np.cumsum(0.00011 + 0.0004 * rng.standard_normal(n))),
            "UNRATE": 4.0 + 0.9 * np.maximum(stress, 0) + 0.05 * rng.standard_normal(n),
        },
        index=idx,
    )
    profile_mark("synthetic_macro_panel_generation")
    close.attrs["source_vintage_records"] = make_synthetic_price_vintage_records(close)
    profile_mark("synthetic_price_vintage_generation")
    close.attrs["decision_asof_index"] = pd.Series(
        pd.DatetimeIndex(idx) + pd.Timedelta(days=1), index=idx
    )
    close.attrs["allow_unattested_synthetic"] = True
    close.attrs["source_kind"] = "synthetic_fixture"
    macro.attrs["source_vintage_records"] = make_synthetic_macro_vintage_records(macro)
    profile_mark("synthetic_macro_vintage_generation")
    macro.attrs["decision_asof_index"] = pd.Series(
        pd.DatetimeIndex(idx) + pd.Timedelta(days=1), index=idx
    )
    macro.attrs["allow_unattested_synthetic"] = True
    macro.attrs["source_kind"] = "synthetic_fixture"
    return {"close": close, "volume": volume, "ohlc": ohlc, "macro": macro}


def _align_decision_asof_index(value, source_index, target_index, label):
    """Align decision clocks by their original timestamps, including sliced panels."""
    if isinstance(value, pd.Series):
        if not value.index.is_unique:
            raise ValueError(f"{label} mapping index must be unique")
        aligned = value.reindex(target_index)
    else:
        values = pd.DatetimeIndex(value)
        if len(values) == len(source_index):
            aligned = pd.Series(values, index=source_index).reindex(target_index)
        elif len(values) == len(target_index):
            aligned = pd.Series(values, index=target_index)
        else:
            raise ValueError(
                f"{label} must be an indexed Series when source panels are sliced"
            )
    if aligned.isna().any():
        raise ValueError(f"{label} has missing timestamps after panel alignment")
    return pd.DatetimeIndex(aligned)


def build_state_from_frames(
    close, volume=None, ohlc=None, macro=None, *, require_point_in_time=True
):
    """Compute the full 10-factor state + reflexive gain from loaded frames."""
    profile_enabled = os.getenv("RFA_E2E_PROFILE") == "1"
    profile_clock = perf_counter()

    def profile_mark(phase: str) -> None:
        nonlocal profile_clock
        if profile_enabled:
            now = perf_counter()
            print(
                f"RFA_PROFILE phase={phase} elapsed_seconds={now - profile_clock:.3f}",
                file=sys.stderr,
                flush=True,
            )
            profile_clock = now

    macro_input = pd.DataFrame() if macro is None else macro
    original_close_index = close.index.copy()
    price_source_receipt = close.attrs.get("source_receipt")
    price_vintage_records = close.attrs.get("source_vintage_records")
    price_decision_asof_index = close.attrs.get("decision_asof_index")
    price_allow_unattested_synthetic = close.attrs.get(
        "allow_unattested_synthetic", False
    )
    macro_source_receipt = macro_input.attrs.get("source_receipt")
    vintage_records = macro_input.attrs.get("source_vintage_records")
    decision_asof_index = macro_input.attrs.get("decision_asof_index")
    allow_unattested_synthetic = macro_input.attrs.get(
        "allow_unattested_synthetic", False
    )

    # Pandas deep-copies DataFrame.attrs during .loc/.copy(), even when the
    # data copy is shallow. Source-vintage metadata can contain large receipt
    # collections, so construct a shallow DataFrame view without attrs before
    # calendar alignment, then restore a shallow metadata mapping. The public
    # DataFrame constructor shares the underlying arrays with copy=False and
    # leaves the caller's attrs untouched.
    close_attrs = dict(close.attrs)
    close = pd.DataFrame(close, copy=False)
    # mixed 24/7 + exchange panels: keep exchange sessions only (see helper)
    close = align_to_trading_calendar(close)
    close.attrs = dict(close_attrs)
    profile_mark("calendar_alignment")
    price_source_use_receipts = []
    if price_vintage_records is None:
        if require_point_in_time:
            raise ValueError("point-in-time state requires per-observation price vintages")
        price_vintage_status = "unattested_provider_snapshot"
    elif price_decision_asof_index is None:
        if require_point_in_time:
            raise ValueError("point-in-time price vintages require decision-as-of timestamps")
        price_vintage_status = "vintages_attached_without_decision_clock"
    else:
        profile_mark("price_decision_clock_alignment_start")
        price_decision_index = _align_decision_asof_index(
            price_decision_asof_index,
            original_close_index,
            close.index,
            "price decision-as-of index",
        )
        profile_mark("price_decision_clock_alignment_complete")
        profile_mark("price_vintage_validation_start")
        price_source_use_receipts = validate_price_vintage_panel(
            close,
            price_vintage_records,
            decision_asof_index=price_decision_index,
            allow_unattested_synthetic=price_allow_unattested_synthetic,
        )
        price_vintage_status = (
            "synthetic_local_first_observed"
            if price_allow_unattested_synthetic
            else "vendor_attested"
        )
    profile_mark("price_vintage_validation")
    if volume is not None:
        volume = volume.reindex(close.index)
    if ohlc:
        ohlc = {k: v.reindex(close.index) for k, v in ohlc.items()}

    if require_point_in_time and not macro_input.empty and vintage_records is None:
        raise ValueError("point-in-time state requires macro source-vintage receipts")
    if not macro_input.empty and vintage_records is not None:
        if decision_asof_index is not None:
            decision_asof_index = _align_decision_asof_index(
                decision_asof_index,
                macro_input.index,
                close.index,
                "synthetic macro decision-as-of index",
            )
        macro = align_macro_to_daily(
            macro_input,
            close.index,
            vintage_records=vintage_records,
            decision_asof_index=decision_asof_index,
            allow_unattested_synthetic=allow_unattested_synthetic,
        )
    else:
        macro = pd.DataFrame(index=close.index)
        macro.attrs["source_provenance_status"] = "omitted_missing_source_vintage_receipts"
        macro.attrs["point_in_time_attested"] = False
        macro.attrs["vendor_vintages_attested"] = False

    profile_mark("macro_vintage_alignment")
    # Pandas propagates and deep-copies attrs through frame operations. The
    # source-use receipts can contain thousands of records, so carrying them
    # through every factor calculation dominates walk-forward runtime. Keep a
    # shallow mapping of the metadata, calculate with clean attrs, then restore
    # it on the state frames before returning.
    close_attrs = close.attrs.copy()
    macro_attrs = macro.attrs.copy()
    close.attrs.clear()
    macro.attrs.clear()
    fincond = factor_financial_conditions(macro)
    fund = factor_fundamentals(macro)
    val = factor_valuation(close, fincond)
    exp = factor_expectations(macro)

    factors = {
        "fundamental": fund,
        "valuation": val,
        "trend": factor_trend(close),
        "expectations": exp,
        "flow": factor_positioning_flow(close, volume),
        "liquidity": factor_liquidity(close, volume, ohlc),
        "credit": fincond[
            [
                c
                for c in ("hy_spread", "hy_spread_z", "d_hy", "ig_spread_z")
                if c in fincond.columns
            ]
        ],
        "fincond": fincond,
        "volatility": factor_volatility(close, ohlc),
        "fragility": None,  # filled below (needs volatility)
    }
    factors["fragility"] = factor_fragility(
        close, factors["volatility"], factors["liquidity"]
    )
    profile_mark("factor_calculation")
    state = MarketState(
        close=close, volume=volume, ohlc=ohlc or {}, macro=macro, factors=factors
    )
    state.data_provenance = {
        "price_source_receipt": price_source_receipt,
        "price_point_in_time_status": price_vintage_status,
        "price_source_use_receipts": [
            {
                "source_id": use.vintage.source_id,
                "source_version": use.vintage.source_version,
                "observation_id": use.vintage.observation_id,
                "revision_id": use.vintage.revision_id,
                "availability_basis": use.availability_basis,
                "source_receipt_sha256": use.vintage.source_receipt_sha256,
                "use_receipt_sha256": use.use_receipt_sha256,
            }
            for use in price_source_use_receipts
        ],
        "price_source_use_receipt_records": [
            source_use_receipt_to_record(use)
            for use in price_source_use_receipts
        ],
        "macro_source_receipt": macro_source_receipt,
        "macro_availability_policy": macro_attrs.get(
            "availability_policy", macro_attrs.get("source_provenance_status")
        ),
        "macro_point_in_time_attested": macro_attrs.get(
            "point_in_time_attested", False
        ),
        "macro_source_use_receipts": macro_attrs.get("source_use_receipts", []),
        "macro_source_use_receipt_records": [
            {
                **source_use_receipt_to_record(use),
                "series_id": summary["series_id"],
            }
            for use, summary in zip(
                macro_attrs.get("source_use_receipt_objects", []),
                macro_attrs.get("source_use_receipts", []),
                strict=True,
            )
        ],
    }
    state.data_provenance["lineage"], state.data_provenance["lineage_error"] = (
        _state_lineage(
            {
                "prices": price_source_use_receipts,
                "macro": macro_attrs.get("source_use_receipt_objects", []),
            },
            close=close,
            macro=macro,
            rules={
                "price": price_vintage_status,
                "macro": state.data_provenance["macro_availability_policy"],
            },
        )
    )
    state_dict = {
        "close": close,
        "expectations": exp,
        "flow": factors["flow"],
        "fincond": fincond,
        "liquidity": factors["liquidity"],
    }
    profile_mark("provenance_receipt_materialization")
    state.gain = estimate_reflexive_gain(state_dict, macro)
    profile_mark("reflexive_gain")
    state.events = shock_decay_study(close)
    profile_mark("event_study")
    close.attrs.update(close_attrs)
    macro.attrs.update(macro_attrs)
    return state


def _panel_sha256(frame: pd.DataFrame) -> str:
    """Digest of a panel's columns, index and values (attrs ignored)."""
    digest = hashlib.sha256(json.dumps([str(c) for c in frame.columns]).encode())
    digest.update(
        pd.util.hash_pandas_object(pd.DataFrame(frame, copy=False), index=True)
        .to_numpy()
        .tobytes()
    )
    return digest.hexdigest()


def _state_lineage(uses_by_dataset, *, close, macro, rules):
    """Provenance envelope (issue #33) binding the state's panels to their receipts.

    Returns ``(envelope_dict, None)``, ``(None, None)`` when no source-use
    receipts exist (unattested or synthetic input carries no lineage), or
    ``(None, reason)`` when the receipts cannot form a valid envelope.
    """
    uses_by_dataset = {k: list(v) for k, v in uses_by_dataset.items() if v}
    if not uses_by_dataset:
        return None, None
    try:
        sources = sources_from_uses(uses_by_dataset)
        decision = max(u.decision_asof for uses in uses_by_dataset.values() for u in uses)
        tz = getattr(close.index, "tz", None)
        panels = {"close": _panel_sha256(close), "macro": _panel_sha256(macro)}
        envelope = (
            ProvenanceEnvelope.from_sources(*sources, decision_asof=decision)
            .then(
                "build-market-state",
                "1",
                hashlib.sha256(json.dumps(panels, sort_keys=True).encode()).hexdigest(),
                performed_at=decision,
                parents=tuple(s.digest for s in sources),
                params=panels,
            )
            .with_semantics(
                instrument_map={str(c): str(c) for c in close.columns},
                frequency="1d",
                timezone=str(tz) if tz is not None else "session-date",
                calendar="exchange-sessions",
            )
            .with_validation(ValidationStatus.PASSED, rules=rules, results=panels)
        )
    except (LineageError, ValueError, TypeError) as exc:
        return None, f"lineage_unavailable: {exc}"[:300]
    return envelope.model_dump(mode="json"), None


def build_state(tickers=None, period="10y", fred_api_key=None):
    """Ingest data (yfinance + FRED) and compute the full 10-factor state."""
    tickers = tickers or list(UNIVERSE)
    px = fetch_prices(tickers, period=period)
    close, volume, ohlc = px["close"], px["volume"], px["ohlc"]

    fred = fetch_fred(api_key=fred_api_key)
    return build_state_from_frames(close, volume, ohlc, fred)


# ---------------------------------------------------------------------------
# 24/7 attachment (non-breaking)
# ---------------------------------------------------------------------------


def attach_offhours(state, paxg):
    """Attach the 24/7 gold sentiment factor to a built MarketState.

    Adds factors["offhours"] and merges weekend_fear into the expectations
    factor. Safe to call on any state; no signature changes elsewhere.
    """
    from .factors import factor_offhours_sentiment

    oh = factor_offhours_sentiment(paxg, state.close.index)
    state.factors["offhours"] = oh
    exp = state.factors.get("expectations")
    if exp is not None and not exp.empty:
        state.factors["expectations"] = exp.join(oh, how="left")
    else:
        state.factors["expectations"] = oh
    return state


# ---------------------------------------------------------------------------
# News attachment (non-breaking): decoupled news DB -> Factor 4
# ---------------------------------------------------------------------------


def attach_news_sentiment(state, db_path=None):
    """Attach agent-fed news sentiment to a built MarketState.

    Adds factors["news"] and merges news_sentiment into the expectations
    factor. Missing or empty DB -> state returned unchanged. The core
    never fetches news; see NEWS_AGENT_CONTRACT.md.
    """
    from data_loader import NewsDB, default_db_path

    from .factors import factor_news_sentiment

    path = db_path or default_db_path()
    if not Path(path).exists():
        return state
    db = NewsDB(path)
    try:
        if db.count() == 0:
            return state
        nf = factor_news_sentiment(db, state.close.index)
    finally:
        db.close()
    if nf.empty or "news_sentiment" not in nf.columns:
        return state
    state.factors["news"] = nf
    exp = state.factors.get("expectations")
    if exp is not None and not exp.empty:
        state.factors["expectations"] = exp.join(
            nf[["news_sentiment", "news_sentiment_z"]], how="left"
        )
    else:
        state.factors["expectations"] = nf
    return state
