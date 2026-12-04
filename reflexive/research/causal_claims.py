"""Research-only causal edge claims with explicit falsification status.

These records are hypotheses, never proven market mechanisms or trading signals.
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class CausalEdgeHypothesis(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    cause: str = Field(min_length=1)
    effect: str = Field(min_length=1)
    mechanism: str = Field(min_length=1)
    source_family: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    observed_at: datetime
    first_available_at: datetime
    strength_estimate: float | None = None
    confidence: float = Field(ge=0, le=1)
    falsification_test: str = Field(min_length=1)
    alternative_explanation: str = Field(min_length=1)
    status: Literal["proposed", "testing", "falsified", "inconclusive"] = "proposed"
    version: int = Field(ge=1)

    @field_validator("observed_at", "first_available_at")
    @classmethod
    def aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("causal evidence requires offset-aware timestamps")
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def validate_claim(self):
        if self.strength_estimate is not None and not math.isfinite(self.strength_estimate):
            raise ValueError("nonfinite causal edge strength")
        if self.cause == self.effect:
            raise ValueError("self-referential edge not permitted")
        if self.first_available_at < self.observed_at:
            raise ValueError("availability predates observation")
        return self


def summarize_causal_claims(claims: list[CausalEdgeHypothesis], *,
                            asof: datetime) -> dict:
    if asof.tzinfo is None:
        raise ValueError("decision cutoff requires timezone")
    cutoff = asof.astimezone(timezone.utc)
    if not all(isinstance(c, CausalEdgeHypothesis) for c in claims):
        raise ValueError("untyped causal claim")
    eligible = [c for c in claims if c.first_available_at <= cutoff]
    keys = [(c.cause, c.effect, c.version) for c in eligible]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate edge versions")
    return {"n_available": len(eligible),
            "n_falsified": sum(c.status == "falsified" for c in eligible),
            "causal_proof_established": False,
            "promotion_authorized": False,
            "broker_execution_allowed": False}
