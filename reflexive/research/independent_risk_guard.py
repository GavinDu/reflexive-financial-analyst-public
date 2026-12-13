"""Independent pre-execution risk screen; advisory and fail-closed.

A passed numeric screen is never a broker authorization. No inferred
thresholds, quote freshness or position data may be silently accepted.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any


def _time(value: Any) -> datetime:
    if not isinstance(value, str):
        raise TypeError("timestamp must be a string")
    if "Z" in value[:-1]:
        raise ValueError("risk timestamp contains embedded Z")
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError("timezone missing")
    return dt.astimezone(UTC)


def _finite(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("numeric evidence must be an int or float")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("nonfinite numeric evidence")
    return result


def screen_new_risk(
    *, evidence: dict[str, Any], policy: dict[str, Any], now: str
) -> dict[str, Any]:
    reasons: list[str] = []
    try:
        cutoff = _time(now)
        if not isinstance(evidence, dict) or not isinstance(policy, dict):
            raise TypeError("risk evidence and policy must be mappings")
        if evidence.get("reconciled") is not True:
            reasons.append("unreconciled_orders_or_positions")
        if evidence.get("kill_switch_clear") is not True:
            reasons.append("operator_halt_or_unknown")
        if evidence.get("calibration_eligible") is not True:
            reasons.append("uncalibrated_alpha")
        if evidence.get("liquidity_verified") is not True:
            reasons.append("liquidity_not_verified")
        if evidence.get("tail_dependence_reviewed") is not True:
            reasons.append("tail_dependence_not_reviewed")
        age = (cutoff - _time(evidence["quote_asof"])).total_seconds()
        max_age = _finite(policy["max_quote_age_seconds"])
        if max_age < 0 or max_age > 86400 or not max_age.is_integer():
            reasons.append("independent_risk_policy_out_of_bounds")
        if age < 0 or age > max_age:
            reasons.append("stale_or_future_quote")
        # These absolute ranges are the typed RiskPolicyV1 contract.
        # A research caller may only tighten them, never widen them.
        for key, limit, cap in (
            ("gross_leverage", "max_gross_leverage", 2.0),
            ("position_concentration", "max_position_concentration", 1.0),
            ("scenario_cvar_loss", "max_scenario_cvar_loss", 1.0),
            ("order_participation", "max_order_participation", 1.0),
            ("turnover", "max_turnover", 2.0),
        ):
            observed = _finite(evidence[key])
            maximum = _finite(policy[limit])
            if maximum < 0 or maximum > cap:
                reasons.append("independent_risk_policy_out_of_bounds")
            if observed < 0 or observed > maximum:
                reasons.append(f"{key}_limit_breached")
        available_cash = _finite(evidence["cash_after_orders"])
        min_cash = _finite(policy["min_cash"])
        if min_cash < 0:
            reasons.append("independent_risk_policy_out_of_bounds")
        if available_cash < 0 or available_cash < min_cash:
            reasons.append("cash_floor_breached")
    except (ValueError, KeyError, TypeError, OverflowError):
        reasons.append("missing_or_invalid_independent_risk_evidence")
    return {
        "numeric_screen_passed": not reasons,
        "new_risk_authorized": False,
        "broker_execution_allowed": False,
        "reason_codes": sorted(set(reasons))
        or ["independent_execution_authorization_required"],
    }
