"""Research causal claims never become proof by assertion."""
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from reflexive.research.causal_claims import (
    CausalEdgeHypothesis, summarize_causal_claims,
)


def claim(**updates):
    return CausalEdgeHypothesis(**({
        "cause": "liquidity", "effect": "equity_returns",
        "mechanism": "funding transmission",
        "source_family": "macro", "source_id": "fixture",
        "observed_at": "2026-11-04T12:00:00Z",
        "first_available_at": "2026-11-07T12:00:00Z",
        "confidence": .99, "falsification_test": "negative control",
        "alternative_explanation": "common shock", "version": 1,
    } | updates))


def test_late_evidence_excluded_and_claim_remains_unproven():
    result = summarize_causal_claims(
        [claim()], asof=datetime(2026, 11, 5, tzinfo=timezone.utc))
    assert result["n_available"] == 0
    assert result["causal_proof_established"] is False


def test_duplicate_version_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        summarize_causal_claims(
            [claim(), claim()], asof=datetime(2026, 11, 8, tzinfo=timezone.utc))


def test_llm_promotional_fields_rejected():
    with pytest.raises(ValidationError):
        claim(broker_execution_allowed=True, status="proven")
