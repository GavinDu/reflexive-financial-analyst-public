"""P26 adversarial first-recorded forecast/outcome evidence integrity."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

import pytest

from reflexive.research.forecast_ledger import (
    ForecastEvidence,
    ForecastEvidenceLedger,
    OutcomeEvidence,
)


def _dt(value):
    return datetime.fromisoformat(value).astimezone(UTC)


def _f(i="1"):
    return ForecastEvidence(
        forecast_id="f-" + i,
        event_id="event-" + i,
        issued_at="2026-11-03T14:00:00Z",
        horizon_sessions=21,
        outcome_definition="GLD-positive-21",
        model_version="research/1",
        feature_snapshot_sha256="a" * 64,
        score=0.7,
    )


def _o(i="1"):
    return OutcomeEvidence(
        forecast_id="f-" + i,
        event_id="event-" + i,
        outcome_definition="GLD-positive-21",
        outcome_at="2026-12-02T21:00:00Z",
        label_available_at="2026-12-03T21:00:00Z",
        label_source_id="unverified-test-export",
        label_source_sha256="b" * 64,
        outcome=1,
    )


def _db(path):
    return ForecastEvidenceLedger(path, clock=lambda: _dt("2026-12-05T14:00:00Z"))


def _populate(db):
    assert db.append_forecast(_f())
    assert db.append_outcome(_o())


@pytest.mark.parametrize(
    "table,field,value",
    [
        ("forecast_evidence", "recorded_at", "2026-11-03T14:01:00+00:00"),
        ("forecast_outcomes", "recorded_at", "2026-12-03T21:00:00+00:00"),
        ("forecast_evidence", "issued_at", "2026-11-02T14:00:00+00:00"),
        ("forecast_evidence", "event_id", "forged-event"),
        ("forecast_outcomes", "payload_sha256", "f" * 64),
    ],
)
def test_modified_forecast_or_label_metadata_fails_all_asof_reads(
    tmp_path, table, field, value
):
    db = _db(tmp_path / "altered.db")
    _populate(db)
    db.conn.execute(f"DROP TRIGGER {table}_no_update")
    db.conn.execute(f"UPDATE {table} SET {field}=?", (value,))
    db.conn.commit()
    # A historical query BEFORE the current write still verifies every row
    # rather than ignoring records made artificially invisible by timestamps.
    with pytest.raises(ValueError, match="receipt integrity"):
        db.calibration_records("2026-11-04T14:00:00Z")
    with pytest.raises(ValueError, match="receipt integrity"):
        db.calibration_records("2026-12-06T14:00:00Z")
    db.close()


def test_exact_forecast_retry_cannot_certify_changed_recorded_at(tmp_path):
    db = _db(tmp_path / "retro.db")
    assert db.append_forecast(_f())
    db.conn.execute("DROP TRIGGER forecast_evidence_no_update")
    db.conn.execute(
        "UPDATE forecast_evidence SET recorded_at=?", ("2026-11-03T14:00:00+00:00",)
    )
    db.conn.commit()
    with pytest.raises(ValueError, match="receipt integrity"):
        db.append_forecast(_f())
    db.close()


def test_outcome_append_checks_forecast_evidence_integrity(tmp_path):
    db = _db(tmp_path / "label.db")
    assert db.append_forecast(_f())
    db.conn.execute("DROP TRIGGER forecast_evidence_no_update")
    db.conn.execute(
        "UPDATE forecast_evidence SET recorded_at=?", ("2026-11-03T14:01:00+00:00",)
    )
    db.conn.commit()
    with pytest.raises(ValueError, match="receipt integrity"):
        db.append_outcome(_o())
    db.close()


def test_good_originals_remain_idempotent_and_time_stable(tmp_path):
    db = _db(tmp_path / "good.db")
    _populate(db)
    before = db.calibration_records("2026-12-06T14:00:00Z")
    assert before["n_outcomes"] == 1
    assert before["n_retrospective_forecasts"] == 1
    assert not db.append_forecast(_f())
    assert not db.append_outcome(_o())
    assert db.calibration_records("2026-12-06T14:00:00Z") == before
    assert db.calibration_records("2026-11-04T14:00:00Z")["n_outcomes"] == 0
    db.close()


def test_populated_legacy_ledger_quarantined_no_retroactive_clock(tmp_path):
    path = tmp_path / "unbound.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE forecast_evidence (forecast_id TEXT PRIMARY KEY,"
        "event_id TEXT, issued_at TEXT, recorded_at TEXT,"
        "payload TEXT, payload_sha256 TEXT)"
    )
    conn.execute(
        "INSERT INTO forecast_evidence VALUES(?,?,?,?,?,?)",
        (
            "f-1",
            "event-1",
            "2026-11-03T14:00:00+00:00",
            "2026-12-05T14:00:00+00:00",
            "{}",
            "a" * 64,
        ),
    )
    conn.commit()
    conn.close()
    with pytest.raises(ValueError, match="quarantine"):
        _db(path)


def test_empty_legacy_ledger_can_migrate_without_provenance_backfill(tmp_path):
    path = tmp_path / "empty.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE forecast_evidence (forecast_id TEXT PRIMARY KEY,"
        "event_id TEXT, issued_at TEXT, recorded_at TEXT,"
        "payload TEXT, payload_sha256 TEXT)"
    )
    conn.execute(
        "CREATE TABLE forecast_outcomes (forecast_id TEXT PRIMARY KEY,"
        "recorded_at TEXT, payload TEXT, payload_sha256 TEXT)"
    )
    conn.commit()
    conn.close()
    db = _db(path)
    _populate(db)
    assert db.calibration_records("2026-12-06T14:00:00Z")["n_outcomes"] == 1
    db.close()


def test_foreign_key_bypass_orphan_label_is_not_replayable(tmp_path):
    path = tmp_path / "orphan.db"
    db = _db(path)
    _populate(db)
    db.close()
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys=OFF")
    conn.execute("DROP TRIGGER forecast_evidence_no_delete")
    conn.execute("DELETE FROM forecast_evidence")
    conn.commit()
    conn.close()
    reopened = _db(path)
    with pytest.raises(ValueError, match="orphaned outcome"):
        reopened.calibration_records("2026-12-06T14:00:00Z")
    reopened.close()
