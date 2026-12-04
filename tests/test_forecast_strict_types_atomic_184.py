"""#184: no Pydantic coercion of forecast/label evidence used for calibration."""
from __future__ import annotations

from datetime import UTC, datetime

import pytest

from reflexive.research.forecast_ledger import (
    ForecastEvidence,
    ForecastEvidenceLedger,
    OutcomeEvidence,
)


def _forecast(**overrides):
    return {
        "forecast_id": "strict-horizon-184",
        "event_id": "unverified-event-184",
        "issued_at": "2026-11-03T14:00:00Z",
        "horizon_sessions": 21,
        "outcome_definition": "GLD-positive-21-sessions",
        "model_version": "unverified-synthetic/1",
        "feature_snapshot_sha256": "a" * 64,
        "score": 0.8,
        "regime": "synthetic",
    } | overrides


def _outcome(**overrides):
    return {
        "forecast_id": "strict-horizon-184",
        "event_id": "unverified-event-184",
        "outcome_definition": "GLD-positive-21-sessions",
        "outcome_at": "2026-12-02T21:00:00Z",
        "label_available_at": "2026-12-03T14:00:00Z",
        "label_source_id": "unverified-synthetic",
        "label_source_sha256": "b" * 64,
        "outcome": 1,
    } | overrides


@pytest.mark.parametrize("bad", [
    True, False, "21", 21.0, 0.0, None,
])
def test_horizon_source_must_be_exact_integer_not_coerced(bad):
    with pytest.raises(ValueError, match="strictly typed integer"):
        ForecastEvidence(**_forecast(horizon_sessions=bad))


@pytest.mark.parametrize("bad", [
    True, False, "0.8", None, [], {}, float("nan"), float("inf"),
])
def test_score_requires_observed_finite_numeric_source_not_text_or_boolean(bad):
    with pytest.raises(ValueError, match="strictly typed numeric|finite"):
        ForecastEvidence(**_forecast(score=bad))


@pytest.mark.parametrize("bad", [
    True, False, 0.0, 1.0, "0", "1", 2, -1, None,
])
def test_binary_outcome_does_not_coerce_bool_float_or_text(bad):
    with pytest.raises(ValueError, match="exactly integer zero or one"):
        OutcomeEvidence(**_outcome(outcome=bad))


def test_ledger_revalidates_copy_update_horizon_score_and_binary_label(tmp_path):
    clock = lambda: datetime(2026, 12, 5, 14, tzinfo=UTC)
    ledger = ForecastEvidenceLedger(tmp_path / "forecast.sqlite3", clock=clock)
    try:
        clean = ForecastEvidence(**_forecast())
        for field, value in (
            ("horizon_sessions", True), ("horizon_sessions", "21"),
            ("score", True), ("score", "0.8"), ("score", float("nan")),
        ):
            with pytest.raises(ValueError):
                ledger.append_forecast(clean.model_copy(update={field: value}))
        # Unknown model_copy fields must not be dropped before validation.
        with pytest.raises(ValueError):
            ledger.append_forecast(clean.model_copy(update={"unreviewed": True}))
        assert ledger.append_forecast(clean)
        label = OutcomeEvidence(**_outcome())
        for bad in (True, False, 1.0, "1"):
            with pytest.raises(ValueError, match="exactly integer zero or one"):
                ledger.append_outcome(label.model_copy(update={"outcome": bad}))
        with pytest.raises(ValueError):
            ledger.append_outcome(label.model_copy(update={"unreviewed": True}))
        assert ledger.append_outcome(label)
        results = ledger.calibration_records("2026-12-05T14:01:00Z")
        assert results["n_outcomes"] == 1
        assert results["records"][0]["score"] == 0.8
        assert results["records"][0]["outcome"] == 1
        assert results["source_truth_attested"] is False
        assert results["promotion_authorized"] is False
        assert results["broker_execution_allowed"] is False
    finally:
        ledger.close()
