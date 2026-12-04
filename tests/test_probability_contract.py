"""No LLM/retrospective/self-declared calibration path to alpha."""
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from reflexive.research.probability_contract import (
    PredictiveForecast, VerifiedObservation, alpha_eligibility,
)


def forecast(**overrides):
    return PredictiveForecast(**({
        "event_id": "CPI", "outcome_definition": "CPI exceeds consensus",
        "event_family": "macro", "issued_at": "2026-11-04T12:00:00Z",
        "horizon_end": "2026-11-05T12:00:00Z",
        "model_sha256": "a" * 64, "data_sha256": "b" * 64,
        "probability": 0.99, "provenance": "original_ex_ante",
    } | overrides))


@pytest.mark.parametrize("origin", ["original_ex_ante", "retrospective", "synthetic"])
def test_forged_calibration_report_never_authorizes_alpha(origin):
    result = alpha_eligibility(
        forecast(provenance=origin),
        calibration_report={"calibration_eligible": True,
                            "promotion_authorized": True,
                            "broker_execution_allowed": True,
                            "brier": 0.01})
    assert result["alpha_sizing_allowed"] is False
    assert result["broker_execution_allowed"] is False


def test_llm_tradeability_fields_rejected():
    with pytest.raises(ValidationError):
        forecast(tradeable=True, approved=True)


def test_future_or_naive_observation_rejected():
    with pytest.raises(ValidationError):
        VerifiedObservation(
            source_id="news", family="macro", observation_id="1",
            published_at="2026-11-04T10:00:00Z",
            first_available_at="2026-11-04T09:00:00Z",
            ingested_at="2026-11-04T12:00:00Z",
            independently_verified=True, content_sha256="a" * 64)
    with pytest.raises(ValidationError):
        forecast(issued_at="2026-11-04T12:00:00")


def test_unverified_observation_cannot_be_typed_as_verified():
    with pytest.raises(ValidationError):
        VerifiedObservation(
            source_id="news", family="macro", observation_id="1",
            published_at="2026-11-04T10:00:00Z",
            first_available_at="2026-11-04T10:00:00Z",
            ingested_at="2026-11-04T12:00:00Z",
            independently_verified=False, content_sha256="a" * 64)
