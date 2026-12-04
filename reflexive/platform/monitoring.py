"""Typed research observability: fail-closed alerts, never a trade permit."""
from __future__ import annotations

from datetime import datetime, timezone
import math

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


def _utc(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else value
    if not isinstance(dt, datetime) or dt.tzinfo is None:
        raise ValueError("monitor timestamps require timezone and date")
    return dt.astimezone(timezone.utc)


class MonitoringPolicy(BaseModel):
    """Versioned operator thresholds, not calibrated universal constants."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = Field(min_length=1)
    max_feed_age_seconds: int = Field(ge=1)
    max_book_age_seconds: int = Field(ge=1)
    max_daily_cvar95: float = Field(gt=0, le=1)
    max_pair_correlation: float = Field(gt=-1, lt=1)
    min_liquidity_ratio: float = Field(ge=0, le=1)
    max_uncertainty_stalled_days: int = Field(ge=1)
    min_calibration_regime_examples: int = Field(ge=1)
    max_brier: float | None = Field(default=None, ge=0, le=1)


class MonitoringSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asof: datetime
    feed_at: datetime
    book_at: datetime
    daily_cvar95: float
    max_pair_correlation: float
    liquidity_ratio: float
    uncertainty_set_size: int = Field(ge=0)
    uncertainty_stalled_days: int = Field(ge=0)
    brier_by_regime: dict[str, float]
    calibration_examples_by_regime: dict[str, int]

    @field_validator("asof", "feed_at", "book_at", mode="before")
    @classmethod
    def require_utc(cls, v):
        return _utc(v)

    @field_validator("daily_cvar95", "max_pair_correlation", "liquidity_ratio")
    @classmethod
    def require_finite(cls, v):
        if not math.isfinite(v):
            raise ValueError("monitor metrics must be finite")
        return v


def evaluate_monitoring(snapshot: dict, policy: MonitoringPolicy, *,
                        now: str) -> dict:
    """Return typed, deterministic warnings; never authorize execution."""
    reasons = []
    observed = {}
    try:
        current = _utc(now)
        item = MonitoringSnapshot.model_validate(snapshot)
        observed = item.model_dump(mode="json")
        for name, value, maximum in (
            ("feed", item.feed_at, policy.max_feed_age_seconds),
            ("book", item.book_at, policy.max_book_age_seconds),
        ):
            age = (current - value).total_seconds()
            if not 0 <= age <= maximum:
                reasons.append(f"{name}_snapshot_stale_or_future")
        if item.asof > current:
            reasons.append("future_risk_snapshot")
        if not 0 <= item.daily_cvar95 <= policy.max_daily_cvar95:
            reasons.append("cvar_budget_breach")
        if not -1 <= item.max_pair_correlation <= policy.max_pair_correlation:
            reasons.append("correlation_concentration_alert")
        if not policy.min_liquidity_ratio <= item.liquidity_ratio <= 1:
            reasons.append("liquidity_discontinuity_alert")
        if (item.uncertainty_set_size > 0 and
                item.uncertainty_stalled_days >= policy.max_uncertainty_stalled_days):
            reasons.append("uncertainty_model_stagnation")
        if not item.brier_by_regime:
            reasons.append("calibration_coverage_missing")
        for regime, brier in item.brier_by_regime.items():
            n = item.calibration_examples_by_regime.get(regime, 0)
            if n < policy.min_calibration_regime_examples:
                reasons.append("regime_calibration_insufficient")
            if not math.isfinite(brier) or not 0 <= brier <= 1:
                reasons.append("invalid_regime_brier")
            if policy.max_brier is not None and brier > policy.max_brier:
                reasons.append("regime_brier_above_operator_limit")
    except (ValidationError, TypeError, ValueError, KeyError, OverflowError):
        reasons.append("missing_or_invalid_monitoring_evidence")
    return {
        "status": "healthy_research_observation" if not reasons else "alert",
        "halt_new_risk_recommended": bool(reasons),
        "broker_execution_allowed": False,
        "alert_codes": sorted(set(reasons)) or ["all_observed_metrics_within_policy"],
        "policy_version": policy.version,
        "observed": observed,
        "scope": "observability_only_not_a_trusted_execution_gate",
    }
