"""Strictly research-only adapter to canonical regime-mixture win/loss engine."""
from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path

import pandas as pd

from reflexive.research.winloss import (
    build_pools,
    forward_regime_probs,
    portfolio_returns_from,
    simulate_asset_returns,
    transition_matrix,
    walk_forward_winloss,
    winloss_metrics,
)
from rfa.backtest import _read_panel


def _unique_weights(pairs: list[tuple[str, object]]) -> dict:
    values = {}
    for symbol, weight in pairs:
        if symbol in values:
            raise ValueError("duplicate forecast portfolio weight key")
        values[symbol] = weight
    return values


def apply(doc: dict, *, prices: str | Path, regimes: str | Path,
          weights: str | Path, horizon: int = 21,
          n_sim: int = 4000, seed: int = 0,
          validate: bool = False, min_train: int = 756) -> dict:
    if (not isinstance(doc, dict) or doc.get("schema") != "rfa/1"):
        raise ValueError("forecast requires an rfa/1 research document")
    # A research-only report must not preserve forged top-level executable
    # permissions through the deepcopy into the returned RFA document.
    if ("broker_execution_allowed" in doc
            and doc["broker_execution_allowed"] is not False):
        raise ValueError("research forecast refuses broker permission")
    gate = doc.get("execution_gate", {})
    if not isinstance(gate, dict):
        raise ValueError("research forecast requires valid execution gate")  # noqa: TRY004
    if ("broker_execution_allowed" in gate
            and gate["broker_execution_allowed"] is not False):
        raise ValueError("research forecast refuses broker permission")
    if (any(type(x) is not int for x in (horizon, n_sim, min_train, seed))
            or not 1 <= horizon <= 252
            or not 100 <= n_sim <= 500_000
            or not 100 <= min_train <= 100_000
            or not 0 <= seed <= (2**32 - 1)
            or type(validate) is not bool):
        raise ValueError("invalid forecast horizon or sample configuration")
    close = _read_panel(prices, positive=True)
    raw = pd.read_csv(regimes, index_col=0)
    if list(raw.columns) != ["regime"]:
        raise ValueError("regimes file must contain exactly the regime column")
    raw.index = pd.to_datetime(raw.index, utc=True, errors="raise")
    if (not raw.index.is_unique or not raw.index.is_monotonic_increasing
            or raw["regime"].isna().any()
            or raw["regime"].astype(str).str.strip().eq("").any()):
        raise ValueError("regime dates must be unique sorted and complete")
    asof = pd.to_datetime(doc.get("asof", close.index[-1]), utc=True)
    close = close.loc[:asof]
    labels = raw["regime"].reindex(close.index)
    if len(close) < horizon + 50 or labels.isna().any():
        raise ValueError("insufficient as-of price/regime history or missing regime labels")
    if raw.index[-1] > asof:
        # Report must never silently ingest future labels, even if the
        # downstream estimator might clip them.
        raise ValueError("regime file includes information after decision asof")
    w = json.loads(Path(weights).read_text(), object_pairs_hook=_unique_weights)
    if (not isinstance(w, dict) or not w
            or any(not isinstance(k, str) or not k.strip()
                   for k in w)):
        raise ValueError("weights must be a nonempty JSON ticker-to-weight mapping")
    if (any(type(value) not in (int, float) for value in w.values())
            or not all(math.isfinite(value) and value >= 0
                       for value in w.values())):
        raise ValueError("weights require typed finite long-only numbers")
    if (set(w) - set(close.columns)) - {"CASH"}:
        raise ValueError("unknown assets or invalid long-only portfolio weights")
    try:
        total = math.fsum(w.values())
    except (OverflowError, ValueError) as exc:
        raise ValueError("invalid forecast portfolio weight budget") from exc
    if not math.isfinite(total) or abs(total - 1) > 1e-12:
        raise ValueError("invalid forecast portfolio weight budget")
    pools = build_pools(close, labels, close.index[-1], horizon=horizon)
    trans = transition_matrix(labels, pools.states)
    state = str(labels.iloc[-1])
    p = forward_regime_probs(state, trans, horizon=horizon)
    simulated = simulate_asset_returns(pools, p, n_sim=n_sim, seed=seed)
    rp = portfolio_returns_from(simulated, pools.assets, w)
    baseline = portfolio_returns_from(pools.unconditional, pools.assets, w)
    metrics = winloss_metrics(rp)
    base = winloss_metrics(baseline)
    evaluation = None
    if validate:
        checked = walk_forward_winloss(
            close, labels, w, horizon=horizon,
            min_train=min_train, n_sim=n_sim, seed=seed)
        evaluation = {"summary": checked["summary"],
                      "folds": checked["folds"].to_dict(orient="records")}
    out = deepcopy(doc)
    out["forecast"] = {
        "schema": "rfa/regime-winloss/1",
        "status": "research_only",
        "asof": close.index[-1].isoformat(),
        "horizon_trading_sessions": horizon,
        "n_historical_windows": pools.stats["n_windows"],
        "regime_probabilities": {k: float(v) for k, v in p.items()},
        "metrics": metrics,
        "unconditional_baseline": base,
        "walk_forward_validation": evaluation,
        "data_sources": {"close": str(prices), "regimes": str(regimes),
                         "weights": str(weights)},
        "data_provenance_verified": False,
        "reason_codes": ["source_labels_need_point_in_time_attestation",
                         "uncalibrated_regime_transition_probabilities"],
        "promotion_authorized": False,
        "broker_execution_allowed": False,
    }
    return out
