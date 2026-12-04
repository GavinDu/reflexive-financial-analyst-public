"""P46 skeptical quant challenger: locally rehashed cross-ledger claims cannot masquerade as PIT."""
import json
from datetime import datetime, timezone
from hashlib import sha256

import pytest

from data_loader.receipts import receipt_sha256
from reflexive.research.forecast_ledger import (
    ForecastEvidence, ForecastEvidenceLedger, OutcomeEvidence,
)


def at(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def forecast():
    return ForecastEvidence(
        forecast_id="forecast-1", event_id="event-1",
        issued_at="2026-11-03T14:00:00Z",
        horizon_sessions=21, outcome_definition="GLD-21-session-positive",
        model_version="research-only/1", feature_snapshot_sha256="a" * 64,
        score=1.0, regime="stress")


def outcome():
    return OutcomeEvidence(
        forecast_id="forecast-1", event_id="event-1",
        outcome_definition="GLD-21-session-positive",
        outcome_at="2026-12-02T21:00:00Z",
        label_available_at="2026-12-03T14:00:00Z",
        label_source_id="fixture-only", label_source_sha256="b" * 64,
        outcome=1)


def ledger(tmp_path, *, forecast_written="2026-11-03T14:01:00Z",
           label_written="2026-12-05T14:00:00Z"):
    clock = [forecast_written]
    store = ForecastEvidenceLedger(
        tmp_path / "forecast.sqlite3", clock=lambda: at(clock[0]))
    store.append_forecast(forecast())
    clock[0] = label_written
    store.append_outcome(outcome())
    return store


def forge_row(store, table, *, payload=None, recorded_at=None):
    """Hostile privileged editor recomputes every local digest and receipt."""
    store.conn.execute(f"DROP TRIGGER {table}_no_update")
    row = store.conn.execute(f"SELECT * FROM {table}").fetchone()
    text = payload if payload is not None else row["payload"]
    stamp = recorded_at or row["recorded_at"]
    digest = sha256(text.encode()).hexdigest()
    kind = ("forecast_evidence" if table == "forecast_evidence"
            else "forecast_outcome")
    receipt = receipt_sha256(
        kind=kind, identity=[row["forecast_id"]],
        recorded_at=stamp, payload_sha256=digest)
    store.conn.execute(
        f"UPDATE {table} SET payload=?, recorded_at=?, payload_sha256=?, "
        "receipt_sha256=? WHERE forecast_id=?",
        (text, stamp, digest, receipt, row["forecast_id"]))
    store.conn.commit()


def assert_all_history_blocked(store):
    # Even a cutoff from before the event must not conceal future tampering.
    with pytest.raises(ValueError, match="archive"):
        store.calibration_records("2026-11-01T00:00:00Z")
    store._clock = lambda: at("2027-01-03T14:00:00Z")
    with pytest.raises(ValueError, match="archive"):
        store.append_forecast(forecast().model_copy(update={
            "forecast_id": "other-forecast", "event_id": "other-event"}))


def test_unchanged_ledger_remains_a_research_only_source(tmp_path):
    store = ledger(tmp_path)
    before = store.calibration_records("2026-12-06T00:00:00Z")
    assert before["n_outcomes"] == 1
    assert before["n_retrospective_forecasts"] == 0
    assert before["prediction_issuance_attested"] is False
    assert before["broker_execution_allowed"] is False
    assert before == store.calibration_records("2026-12-06T00:00:00Z")
    store.close()


def test_forged_forecast_recorded_before_asserted_issuance_is_caught(tmp_path):
    store = ledger(tmp_path)
    forge_row(store, "forecast_evidence",
              recorded_at="2026-11-03T13:59:00+00:00")
    with pytest.raises(ValueError, match="forecast archive evidence predates"):
        store.calibration_records("2026-11-01T00:00:00Z")
    store.close()


def test_forged_label_recorded_before_label_was_available_is_caught(tmp_path):
    store = ledger(tmp_path)
    forge_row(store, "forecast_outcomes",
              recorded_at="2026-12-03T13:59:00+00:00")
    with pytest.raises(ValueError, match="outcome archive evidence predates"):
        store.calibration_records("2026-11-01T00:00:00Z")
    store.close()


def test_rehashed_label_event_substitution_is_caught_before_cutoff(tmp_path):
    store = ledger(tmp_path)
    changed = outcome().model_copy(update={"event_id": "other-event"})
    forge_row(store, "forecast_outcomes",
              payload=json.dumps(changed.model_dump(mode="json"),
                                 sort_keys=True, separators=(",", ":")))
    assert_all_history_blocked(store)
    store.close()


def test_rehashed_label_outcome_definition_substitution_is_caught(tmp_path):
    store = ledger(tmp_path)
    changed = outcome().model_copy(update={
        "outcome_definition": "other-asset-21-session-positive"})
    forge_row(store, "forecast_outcomes",
              payload=json.dumps(changed.model_dump(mode="json"),
                                 sort_keys=True, separators=(",", ":")))
    assert_all_history_blocked(store)
    store.close()


def test_forged_label_recorded_before_original_forecast_is_caught(tmp_path):
    # Retrospective original forecast is allowed as descriptive data,
    # but a new outcome cannot have been locally recorded before it.
    store = ledger(tmp_path, forecast_written="2027-01-01T14:00:00Z",
                   label_written="2027-01-02T14:00:00Z")
    forge_row(store, "forecast_outcomes",
              recorded_at="2026-12-12T14:00:00+00:00")
    with pytest.raises(ValueError, match="outcome archive evidence predates"):
        store.calibration_records("2026-11-01T00:00:00Z")
    store.close()


def test_recording_original_forecast_at_same_instant_of_issuance_is_valid(tmp_path):
    store = ForecastEvidenceLedger(
        tmp_path / "same-time.sqlite3",
        clock=lambda: at("2026-11-03T14:00:00Z"))
    assert store.append_forecast(forecast())
    assert store.calibration_records("2026-11-04T00:00:00Z")["n_outcomes"] == 0
    store.close()
