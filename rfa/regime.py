"""Classify a coarse market regime from supplied indicators only.

The classifier is deliberately transparent: it does not fetch data and it
never invents a regime when no indicators are present.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any


def classify(indicators: dict[str, Any]) -> dict[str, Any]:
    trend = float(indicators.get("trend", 0.0) or 0.0)
    volatility = float(indicators.get("volatility", 0.0) or 0.0)
    credit = float(indicators.get("credit_stress", 0.0) or 0.0)
    rate = float(indicators.get("real_yield_change", 0.0) or 0.0)
    reasons = []
    if not indicators:
        return {"label": "unknown", "scalar": 1.0, "confidence": 0.0,
                "reason_codes": ["missing_regime_inputs"], "inputs": {}}
    if credit >= 1.0 or volatility >= 1.0:
        label, scalar = "constraint", 0.35
        reasons.append("stress_above_threshold")
    elif trend < -0.5 and credit > 0.3:
        label, scalar = "inversion", 0.55
        reasons.append("negative_trend_with_credit_stress")
    elif trend > 0.6 and volatility < 0.8:
        label, scalar = "expansion", 1.0
        reasons.append("positive_trend_low_stress")
    elif trend > 0.8 and volatility >= 0.8:
        label, scalar = "overheated", 0.75
        reasons.append("positive_trend_with_high_volatility")
    elif abs(trend) < 0.25 and abs(rate) < 0.25 and credit < 0.3:
        label, scalar = "stable", 0.9
        reasons.append("balanced_inputs")
    else:
        label, scalar = "transition", 0.7
        reasons.append("mixed_inputs")
    confidence = min(1.0, 0.25 + 0.15 * len(indicators))
    return {"label": label, "scalar": scalar, "confidence": confidence,
            "reason_codes": reasons, "inputs": deepcopy(indicators)}


def apply(doc: dict, indicators: dict[str, Any] | None = None) -> dict:
    out = deepcopy(doc)
    supplied = indicators if indicators is not None else doc.get("market", {})
    out["regime"] = classify(supplied or {})
    return out
