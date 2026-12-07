"""Current-news -> factor pressures -> conflict detection.

An LLM (or the news agent) translates news into structured events; THIS
module is quantitative: it aggregates event pressures onto interpretable
economic factors and finds where factors push the same asset in opposite
directions. The output is "which factor is dominating", not a price.
"""

from __future__ import annotations

import pandas as pd

# v1 heuristic map: news event_type -> {economic factor: pressure in [-1,1]}.
# Calibrate against the Event x Asset matrix; do not treat as physics.
EVENT_FACTOR_PRESSURE = {
    "energy": {
        "oil": +1.0,
        "gold": +0.4,
        "equities": -0.4,
        "rates": +0.2,
        "usd": +0.2,
        "credit": -0.3,
    },
    "geopolitical": {
        "gold": +1.0,
        "oil": +0.6,
        "equities": -0.6,
        "usd": +0.3,
        "rates": -0.3,
        "credit": -0.4,
    },
    "macro": {
        "rates": +0.8,
        "equities": -0.5,
        "gold": -0.4,
        "usd": +0.5,
        "credit": -0.3,
        "oil": +0.1,
    },
    "policy": {
        "equities": -0.3,
        "usd": +0.4,
        "rates": +0.3,
        "gold": +0.2,
        "oil": +0.2,
        "credit": -0.2,
    },
    "earnings": {
        "equities": +0.7,
        "credit": +0.3,
        "gold": -0.1,
        "rates": +0.1,
        "usd": 0.0,
        "oil": 0.0,
    },
    "credit": {
        "credit": -1.0,
        "equities": -0.7,
        "rates": -0.4,
        "gold": +0.3,
        "usd": +0.2,
        "oil": -0.2,
    },
    "market_structure": {
        "equities": -0.5,
        "gold": 0.0,
        "oil": 0.0,
        "rates": -0.2,
        "usd": +0.2,
        "credit": -0.4,
    },
    "tech": {
        "equities": +0.5,
        "gold": 0.0,
        "oil": +0.1,
        "rates": +0.2,
        "usd": 0.0,
        "credit": +0.1,
    },
    "price_shock": {},
    "labeled": {},
}


def current_pressures(news_events: list) -> pd.Series:
    """Aggregate news events -> per-factor pressure.

    Weight = severity x reliability x |sentiment|; sign follows the
    pressure map (sentiment magnitude only scales -- direction comes from
    the economic logic of the event type, not the article's tone).
    """
    from data_loader import EventType

    press: dict[str, float] = {}
    for e in news_events:
        et = (
            e.event_type.value
            if isinstance(e.event_type, EventType)
            else str(e.event_type)
        )
        mapping = EVENT_FACTOR_PRESSURE.get(et, {})
        w = float(e.severity) * float(e.reliability)
        mag = max(abs(float(e.sentiment)), 0.3)  # weak tone still counts
        for factor, p in mapping.items():
            press[factor] = press.get(factor, 0.0) + w * mag * p
    s = pd.Series(press)
    return s / s.abs().max() if len(s) and s.abs().max() > 0 else s


def detect_conflicts(
    pressures: pd.Series, betas: pd.DataFrame, assets: list[str], min_leg: float = 0.15
) -> pd.DataFrame:
    """Per asset: which factors push hardest in each direction.

    contribution = beta(asset, factor) x pressure(factor). A conflict is
    when the strongest positive and strongest negative legs are both
    material: the asset is being pulled apart, and the question is which
    factor dominates.
    """
    rows = []
    for a in assets:
        if a not in betas.index:
            continue
        contrib = betas.loc[a] * pressures
        contrib = contrib.dropna()
        if contrib.empty:
            continue
        pos = contrib[contrib > 0]
        neg = contrib[contrib < 0]
        top_pos = pos.idxmax() if len(pos) else None
        top_neg = neg.idxmin() if len(neg) else None
        conflict = (
            top_pos is not None
            and top_neg is not None
            and pos.max() >= min_leg
            and (-neg.min()) >= min_leg
        )
        rows.append(
            {
                "asset": a,
                "net_pressure": float(contrib.sum()),
                "top_bullish": top_pos,
                "bullish_leg": float(pos.max()) if top_pos else 0.0,
                "top_bearish": top_neg,
                "bearish_leg": float(-neg.min()) if top_neg else 0.0,
                "conflict": bool(conflict),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("net_pressure", ascending=False).reset_index(drop=True)
    return df


def asset_factor_betas(
    econ_factors: pd.DataFrame,
    returns: pd.DataFrame,
    assets: list[str],
    window: int = 126,
) -> pd.DataFrame:
    """Trailing-window betas of assets on the interpretable factors."""
    import numpy as np

    X = econ_factors.tail(window).values
    out = {}
    for a in assets:
        if a not in returns.columns:
            continue
        y = returns[a].tail(window).values
        mask = ~(np.isnan(y) | np.isnan(X).any(axis=1))
        if mask.sum() < 63:
            continue
        X1 = np.column_stack([np.ones(mask.sum()), X[mask]])
        coef, *_ = np.linalg.lstsq(X1, y[mask], rcond=None)
        out[a] = coef[1:]
    return pd.DataFrame(out, index=econ_factors.columns).T
