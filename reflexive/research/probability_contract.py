"""Research-only typed probability evidence and alpha eligibility firewall."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class EvidenceStage(str, Enum):
    LLM_PROPOSAL = "llm_proposal"
    VERIFIED_OBSERVATION = "verified_observation"
    BAYESIAN_RESEARCH = "bayesian_research"
    PREDICTIVE_FORECAST = "predictive_forecast"
    CALIBRATED_FORECAST = "calibrated_forecast"


class VerifiedObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    source_id: str = Field(min_length=1)
    family: str = Field(min_length=1)
    observation_id: str = Field(min_length=1)
    published_at: datetime
    first_available_at: datetime
    ingested_at: datetime
    independently_verified: Literal[True]
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("published_at", "first_available_at", "ingested_at")
    @classmethod
    def aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("timezone-aware observation required")
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def ordered(self):
        if not self.published_at <= self.first_available_at <= self.ingested_at:
            raise ValueError("inconsistent observation availability")
        return self


class PredictiveForecast(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    event_id: str = Field(min_length=1)
    outcome_definition: str = Field(min_length=1)
    event_family: str = Field(min_length=1)
    issued_at: datetime
    horizon_end: datetime
    model_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    data_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    probability: float = Field(ge=0, le=1)
    provenance: Literal["original_ex_ante", "retrospective", "synthetic"]

    @field_validator("issued_at", "horizon_end")
    @classmethod
    def aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("forecast timestamps require UTC offset")
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def chronological(self):
        if self.horizon_end <= self.issued_at:
            raise ValueError("forecast horizon must follow issuance")
        if not math.isfinite(self.probability):
            raise ValueError("probability must be finite")
        return self


def alpha_eligibility(forecast: PredictiveForecast, *,
                      calibration_report: dict | None) -> dict:
    """Never grant risk-on sizing from caller-controlled calibration fields.

    An independently authenticated promotion service must separately verify
    the forecast ledger, labels, calibration report and governance permit.
    """
    reasons = ["independent_calibration_attestation_required"]
    if forecast.provenance != "original_ex_ante":
        reasons.append("non_ex_ante_forecast")
    if not isinstance(calibration_report, dict) or calibration_report.get(
            "calibration_eligible") is not True:
        reasons.append("calibration_missing_or_inconclusive")
    return {
        "alpha_sizing_allowed": False,
        "broker_execution_allowed": False,
        "reason_codes": sorted(set(reasons)),
    }
