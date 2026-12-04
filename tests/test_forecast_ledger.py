"""Challenger: immutable PIT evidence is not an as-of backfilled label."""
from __future__ import annotations

from datetime import datetime, timezone
import sqlite3

import pytest

from reflexive.research.forecast_ledger import (
    ForecastEvidence, ForecastEvidenceLedger, OutcomeEvidence,
)
from reflexive.research.probability_calibration import chronological_calibration


def _date(iso):
    return datetime.fromisoformat(iso.replace("Z", "+00:00"))


def _forecast(i=1, issued="2026-11-03T14:00:00Z", event="event-1"):
    return ForecastEvidence(
        forecast_id=f"forecast-{i}", event_id=event, issued_at=issued,
        horizon_sessions=21, outcome_definition="GLD-positive-21-sessions",
        model_version="research-model/1",
        feature_snapshot_sha256="a" * 64,
        score=0.8, regime="research-test")


def _outcome(i=1, event="event-1", outcome=1, available="2026-12-03T14:00:00Z"):
    return OutcomeEvidence(
        forecast_id=f"forecast-{i}", event_id=event,
        outcome_definition="GLD-positive-21-sessions",
        outcome_at="2026-12-02T21:00:00Z",
        label_available_at=available,
        label_source_id="unverified-fixture-export",
        label_source_sha256="b" * 64,
        outcome=outcome)


def test_immutable_prediction_and_late_ingested_label_cannot_rewrite_prior_asof(tmp_path):
    now = ["2026-11-03T14:01:00Z"]
    ledger = ForecastEvidenceLedger(
        tmp_path / "predictions.sqlite3", clock=lambda: _date(now[0]))
    assert ledger.append_forecast(_forecast())
    assert not ledger.append_forecast(_forecast())
    assert ledger.calibration_records("2026-11-04T15:00:00Z")["n_outcomes"] == 0
    now[0] = "2026-12-05T14:00:00Z"
    assert ledger.append_outcome(_outcome())
    assert not ledger.append_outcome(_outcome())
    assert ledger.calibration_records("2026-12-04T23:00:00Z")["n_outcomes"] == 0
    snap = ledger.calibration_records("2026-12-05T14:01:00Z")
    assert snap["n_outcomes"] == 1
    assert snap["records"][0]["label_available_at"] == "2026-12-05T14:00:00+00:00"
    assert not snap["source_truth_attested"]
    assert not snap["broker_execution_allowed"]
    with pytest.raises(ValueError, match="immutable"):
        ledger.append_outcome(_outcome(outcome=0))
    with pytest.raises(ValueError, match="immutable"):
        ledger.append_forecast(_forecast().model_copy(update={"score": 0.2}))
    assert snap == ledger.calibration_records("2026-12-05T14:01:00Z")
    with pytest.raises(sqlite3.IntegrityError):
        ledger.conn.execute("UPDATE forecast_outcomes SET payload='tampered'")
    with pytest.raises(sqlite3.IntegrityError):
        ledger.conn.execute("DELETE FROM forecast_evidence")
    ledger.close()


def test_outcome_requires_matured_independent_timed_evidence(tmp_path):
    ledger = ForecastEvidenceLedger(
        tmp_path / "predictions.sqlite3",
        clock=lambda: _date("2026-12-05T14:00:00Z"))
    with pytest.raises(ValueError, match="without previously recorded"):
        ledger.append_outcome(_outcome())
    ledger.append_forecast(_forecast())
    with pytest.raises(ValueError, match="disagrees"):
        ledger.append_outcome(_outcome(event="different-event"))
    with pytest.raises(ValueError, match="before event"):
        _outcome().model_copy(update={
            "label_available_at": _date("2026-12-01T00:00:00Z")})
        OutcomeEvidence(
            forecast_id="forecast-1", event_id="event-1",
            outcome_definition="GLD-positive-21-sessions",
            outcome_at="2026-12-02T21:00:00Z",
            label_available_at="2026-12-01T00:00:00Z",
            label_source_id="test", label_source_sha256="b"*64, outcome=1)
    with pytest.raises(ValueError, match="before its asserted"):
        ledger.append_outcome(_outcome(available="2026-12-06T00:00:00Z"))
    with pytest.raises(ValueError, match="binary|Input should"):
        OutcomeEvidence(
            forecast_id="forecast-1", event_id="event-1",
            outcome_definition="GLD-positive-21-sessions",
            outcome_at="2026-12-02T21:00:00Z",
            label_available_at="2026-12-03T00:00:00Z",
            label_source_id="test", label_source_sha256="b"*64,
            outcome=0.3)
    ledger.close()


def test_distinct_forecast_ids_reusing_same_event_are_not_independent_folds(tmp_path):
    ledger = ForecastEvidenceLedger(
        tmp_path / "predictions.sqlite3",
        clock=lambda: _date("2027-01-01T14:00:00Z"))
    ledger.append_forecast(_forecast(1, issued="2026-11-03T14:00:00Z"))
    ledger.append_forecast(_forecast(2, issued="2026-11-04T14:00:00Z"))
    ledger.append_outcome(_outcome(1))
    ledger.append_outcome(_outcome(2))
    with pytest.raises(ValueError, match="repeated event"):
        ledger.calibration_records("2027-01-02T00:00:00Z")
    ledger.close()


def test_backfilled_forecasts_not_visible_to_past_training(tmp_path):
    ledger = ForecastEvidenceLedger(
        tmp_path / "predictions.sqlite3",
        clock=lambda: _date("2026-12-05T14:00:00Z"))
    ledger.append_forecast(_forecast())
    ledger.append_outcome(_outcome())
    assert ledger.calibration_records("2026-11-06T14:00:00Z")["records"] == []
    present = ledger.calibration_records("2026-12-06T14:00:00Z")
    assert present["n_outcomes"] == 1
    assert chronological_calibration(
        present["records"], min_train=10, min_test=10)["status"] == "insufficient_evidence"
    ledger.close()


def test_clock_rollback_rejected_for_future_appends(tmp_path):
    now = ["2026-11-03T14:01:00Z"]
    ledger = ForecastEvidenceLedger(
        tmp_path / "predictions.sqlite3", clock=lambda: _date(now[0]))
    ledger.append_forecast(_forecast())
    now[0] = "2026-11-03T14:00:30Z"
    with pytest.raises(ValueError, match="clock moved backward"):
        ledger.append_forecast(_forecast(2, event="event-2"))
    ledger.close()


def test_typed_model_copy_does_not_bypass_boundary_validation(tmp_path):
    now = "2026-12-05T14:00:00Z"
    ledger = ForecastEvidenceLedger(
        tmp_path / "typed.sqlite3", clock=lambda: _date(now))
    forged = _forecast().model_copy(update={"score": float("nan")})
    with pytest.raises(ValueError, match="finite"):
        ledger.append_forecast(forged)
    ledger.append_forecast(_forecast())
    forged_label = _outcome().model_copy(update={"outcome": 7})
    with pytest.raises(ValueError, match="Input should"):
        ledger.append_outcome(forged_label)
    assert ledger.calibration_records(now)["n_outcomes"] == 0
    ledger.close()


def test_cross_horizon_same_event_not_counted_twice(tmp_path):
    ledger = ForecastEvidenceLedger(
        tmp_path / "horizons.sqlite3",
        clock=lambda: _date("2027-01-01T14:00:00Z"))
    ledger.append_forecast(_forecast(1))
    second = _forecast(2, issued="2026-11-04T14:00:00Z").model_copy(
        update={"horizon_sessions": 5})
    ledger.append_forecast(second)
    ledger.append_outcome(_outcome(1))
    ledger.append_outcome(_outcome(2))
    with pytest.raises(ValueError, match="repeated event"):
        ledger.calibration_records("2027-01-02T00:00:00Z")
    ledger.close()


def test_rfa_calibration_adapter_uses_ledger_asof_and_remains_research_only(tmp_path):
    from rfa.calibration import apply
    ledger_file = tmp_path / "evidence.sqlite3"
    db = ForecastEvidenceLedger(
        ledger_file, clock=lambda: _date("2026-12-05T14:00:00Z"))
    db.append_forecast(_forecast())
    db.append_outcome(_outcome())
    db.close()
    old = apply({"schema": "rfa/1", "asof": "2026-11-05T14:00:00Z"},
                ledger_db=ledger_file)
    assert old["calibration"]["evidence_snapshot"]["n_outcomes"] == 0
    present = apply({"schema": "rfa/1", "asof": "2026-12-06T14:00:00Z"},
                    ledger_db=ledger_file)
    snap = present["calibration"]["evidence_snapshot"]
    assert snap["n_outcomes"] == 1
    assert present["calibration"]["results"]["status"] == "insufficient_evidence"
    assert present["calibration"]["broker_execution_allowed"] is False
    with pytest.raises(ValueError, match="exactly one"):
        apply({"schema": "rfa/1", "asof": "2026-12-06T14:00:00Z"},
              ledger_db=ledger_file, forecasts=tmp_path / "forecasts.json")


def test_ledger_cli_respects_asof_and_denies_promotion(tmp_path):
    import json
    import subprocess
    import sys
    dbfile = tmp_path / "test.sqlite3"
    db = ForecastEvidenceLedger(
        dbfile, clock=lambda: _date("2026-12-05T14:00:00Z"))
    db.append_forecast(_forecast())
    db.append_outcome(_outcome())
    db.close()
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    run = subprocess.run(
        [sys.executable, "scripts/rfa-calibrate",
         "--ledger-db", str(dbfile)],
        cwd=root, input=json.dumps({"schema":"rfa/1",
                                    "asof":"2026-11-05T14:00:00Z"}),
        text=True, capture_output=True, check=True)
    report = json.loads(run.stdout)["calibration"]
    assert report["evidence_snapshot"]["n_outcomes"] == 0
    assert report["results"]["calibration_eligible"] is False
    assert report["broker_execution_allowed"] is False


def test_late_backfilled_forecast_cannot_receive_positive_calibration(tmp_path, monkeypatch):
    from rfa import calibration

    path = tmp_path / "retro.sqlite3"
    store = ForecastEvidenceLedger(
        path, clock=lambda: _date("2026-12-05T14:00:00Z"))
    store.append_forecast(_forecast())
    store.append_outcome(_outcome())
    store.close()
    inspection = ForecastEvidenceLedger(path)
    try:
        snapshot = inspection.calibration_records("2026-12-06T14:00:00Z")
    finally:
        inspection.close()
    assert snapshot["n_outcomes"] == 1
    assert snapshot["n_retrospective_forecasts"] == 1
    assert snapshot["records"][0]["recorded_after_outcome"] is True
    # The challenger injects a fake positive downstream statistic to check
    # that a retrospective ledger cannot be portrayed as ex-ante skill.
    monkeypatch.setattr(calibration, "chronological_calibration",
                        lambda *args, **kwargs: {
                            "status": "holdout_pass", "calibration_eligible": True,
                            "reason_codes": ["positive_holdout_brier_skill"]})
    output = calibration.apply(
        {"schema": "rfa/1", "asof": "2026-12-06T14:00:00Z"},
        ledger_db=path)["calibration"]
    assert output["results"]["status"] == "hindsight_contaminated"
    assert not output["results"]["calibration_eligible"]
    assert "forecast_first_recorded_after_outcome" in output["results"]["reason_codes"]
    assert output["broker_execution_allowed"] is False
