"""Transparent, research-only coarse regime classifier.

Never infer absent macro inputs to be observed zero. An unknown regime must not
generate an implicit positive sizing governor. This is NOT a calibrated regime.
"""
from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

_REQUIRED = ("trend", "volatility", "credit_stress")
_OPTIONAL = ("real_yield_change",)


def _unknown(indicators: dict[str, Any], reason: str) -> dict[str, Any]:
    return {
        "label": "unknown", "scalar": 0.0, "confidence": 0.0,
        "reason_codes": [reason], "inputs": deepcopy(indicators),
        "forecast_calibrated": False,
        "source_first_available_attested": False,
    }


def _finite_indicator(indicators: dict[str, Any], name: str) -> float:
    value = indicators[name]
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite JSON number")
    try:
        number = float(value)
    except (OverflowError, ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be a finite JSON number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite JSON number")
    return number


def _require_mapping(value: object, message: str) -> None:
    """Reject non-dict inputs before public research-boundary translation."""
    if not isinstance(value, dict):
        raise TypeError(message)


def classify(indicators: dict[str, Any]) -> dict[str, Any]:
    """Return an explicit unknown if any of three core readings is absent."""
    _require_mapping(indicators, "regime indicators must be a mapping")
    if not indicators:
        return _unknown(indicators, "missing_regime_inputs")
    if any(name not in indicators or indicators[name] is None for name in _REQUIRED):
        return _unknown(indicators, "missing_core_regime_indicators")
    parsed = {
        name: _finite_indicator(indicators, name)
        for name in _REQUIRED
    }
    if "real_yield_change" in indicators:
        parsed["real_yield_change"] = _finite_indicator(
            indicators, "real_yield_change")
    trend = parsed["trend"]
    volatility = parsed["volatility"]
    credit = parsed["credit_stress"]
    rate = parsed.get("real_yield_change", 0.0)
    reasons = []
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
    # Unknown caller metadata is not one extra corroborating indicator.
    confidence = min(1.0, 0.25 + 0.15 * len(parsed))
    return {
        "label": label, "scalar": scalar, "confidence": confidence,
        "reason_codes": reasons, "inputs": deepcopy(indicators),
        "forecast_calibrated": False,
        "source_first_available_attested": False,
    }


def apply(doc: dict, indicators: dict[str, Any] | None = None) -> dict:
    try:
        _require_mapping(doc, "RFA document must be a mapping")
    except TypeError as exc:
        raise ValueError(str(exc)) from None
    out = deepcopy(doc)
    supplied = indicators if indicators is not None else doc.get("market", {})
    if indicators is None and "market" in doc and doc["market"] is None:
        raise ValueError("regime indicators must be a mapping")
    out["regime"] = classify(supplied)
    return out
