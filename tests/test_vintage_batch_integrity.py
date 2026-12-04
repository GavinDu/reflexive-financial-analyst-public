"""P23: vintage batch idempotence must attest original stored rows."""
from datetime import UTC, datetime
import sqlite3

import pytest

from data_loader.vintages import VintageStore, VintageValue


def _at(text):
    return datetime.fromisoformat(text).astimezone(UTC)


def _event(value=301.4, revision="v1"):
    return VintageValue(
        kind="macro", source="provider", series="CPI",
        observation_time=_at("2026-10-31T00:00:00Z"),
        published_at=_at("2026-11-04T13:00:00Z"),
        fetched_at=_at("2026-11-05T15:00:00Z"),
        value=value, revision_ref=revision)


def _store(path):
    return VintageStore(
        path, clock=lambda: _at("2026-11-06T16:00:00Z"))


def test_valid_exact_reimport_is_readonly_and_traced(tmp_path):
    store = _store(tmp_path / "original.db")
    first = store.append_many([_event()])
    receipt = store.conn.execute(
        "SELECT receipt_sha256 FROM vintage_import_batches").fetchone()[0]
    before = store.asof("2026-11-07T12:00:00Z")
    again = store.append_many([_event()])
    assert again["already_imported"] is True
    assert again["n_inserted"] == 0
    assert again["recorded_at"] == first["recorded_at"]
    assert store.asof("2026-11-07T12:00:00Z") == before
    assert store.conn.execute(
        "SELECT COUNT(*) FROM vintage_values").fetchone()[0] == 1
    assert store.conn.execute(
        "SELECT receipt_sha256 FROM vintage_import_batches").fetchone()[0] == receipt
    store.close()


def test_reimport_fails_if_original_observation_was_deleted(tmp_path):
    store = _store(tmp_path / "deleted.db")
    store.append_many([_event()])
    store.conn.execute("DROP TRIGGER vintage_no_delete")
    store.conn.execute("DELETE FROM vintage_values")
    store.conn.commit()
    with pytest.raises(ValueError, match="original imported vintage revision missing"):
        store.append_many([_event()])
    assert store.conn.execute(
        "SELECT COUNT(*) FROM vintage_values").fetchone()[0] == 0
    store.close()


def test_reimport_fails_if_original_revision_was_replaced_later(tmp_path):
    store = _store(tmp_path / "replaced.db")
    store.append_many([_event()])
    store.conn.execute("DROP TRIGGER vintage_no_delete")
    store.conn.execute("DELETE FROM vintage_values")
    store.conn.commit()
    store._clock = lambda: _at("2026-11-08T16:00:00Z")
    # A batch-member receipt now makes the original deleted row visible
    # before a standalone append. Never forge a newer local replacement.
    with pytest.raises(ValueError, match="original imported vintage revision missing"):
        store.append(_event())
    with pytest.raises(ValueError, match="original imported vintage revision missing"):
        store.append_many([_event()])
    assert store.conn.execute(
        "SELECT COUNT(*) FROM vintage_values").fetchone()[0] == 0
    store.close()


@pytest.mark.parametrize("field,value", [
    ("imported_at", "2026-11-03T14:00:00+00:00"),
    ("n_rows", 2), ("n_inserted", 0), ("n_idempotent", 1),
    ("payload_sha256", "a" * 64),
])
def test_changed_batch_metadata_is_detected_before_reimport(tmp_path, field, value):
    store = _store(tmp_path / "tamper.db")
    store.append_many([_event()])
    store.conn.execute("DROP TRIGGER vintage_batch_no_update")
    store.conn.execute(f"UPDATE vintage_import_batches SET {field}=?", (value,))
    store.conn.commit()
    with pytest.raises(ValueError, match="batch receipt integrity"):
        store.append_many([_event()])
    store.close()


def test_old_populated_batch_without_original_receipt_is_quarantined(tmp_path):
    path = tmp_path / "legacy.db"
    store = _store(path)
    store.close()
    conn = sqlite3.connect(path)
    conn.execute("DROP TABLE vintage_import_batches")
    conn.execute(
        "CREATE TABLE vintage_import_batches("
        "batch_sha256 TEXT PRIMARY KEY,source_file_sha256 TEXT,"
        "payload_sha256 TEXT,imported_at TEXT,n_rows INTEGER,"
        "n_inserted INTEGER,n_idempotent INTEGER)")
    conn.execute(
        "INSERT INTO vintage_import_batches VALUES (?,?,?,?,?,?,?)",
        ("b" * 64, None, "a" * 64, "2026-11-06T16:00:00+00:00", 1, 1, 0))
    conn.commit()
    conn.close()
    with pytest.raises(ValueError, match="quarantine and reimport"):
        _store(path)


def test_empty_legacy_batch_schema_can_be_upgraded(tmp_path):
    path = tmp_path / "empty-legacy.db"
    store = _store(path)
    store.close()
    conn = sqlite3.connect(path)
    conn.execute("DROP TABLE vintage_import_batches")
    conn.execute(
        "CREATE TABLE vintage_import_batches("
        "batch_sha256 TEXT PRIMARY KEY,source_file_sha256 TEXT,"
        "payload_sha256 TEXT,imported_at TEXT,n_rows INTEGER,"
        "n_inserted INTEGER,n_idempotent INTEGER)")
    conn.commit()
    conn.close()
    upgraded = _store(path)
    upgraded.append_many([_event()])
    assert upgraded.append_many([_event()])["already_imported"]
    upgraded.close()


def test_asof_read_rejects_corrupted_batch_receipt(tmp_path):
    """A historical decision must not silently accept a tampered batch."""
    store = _store(tmp_path / "asof-corrupt.db")
    store.append_many([_event()])
    before = store.asof("2026-11-07T12:00:00Z")
    assert before["n_observations"] == 1
    store.conn.execute("DROP TRIGGER vintage_batch_no_update")
    store.conn.execute(
        "UPDATE vintage_import_batches SET n_inserted=0")
    store.conn.commit()
    with pytest.raises(ValueError, match="batch receipt integrity"):
        store.asof("2026-11-07T12:00:00Z")
    with pytest.raises(ValueError, match="batch receipt integrity"):
        store.asof("2026-11-01T12:00:00Z")
    store.close()


def test_asof_frame_propagates_batch_integrity_failure(tmp_path):
    import pandas as pd

    store = _store(tmp_path / "frame-corrupt.db")
    store.append_many([_event()])
    store.conn.execute("DROP TRIGGER vintage_batch_no_update")
    store.conn.execute(
        "UPDATE vintage_import_batches SET imported_at=?",
        ("2026-11-05T16:00:00+00:00",))
    store.conn.commit()
    with pytest.raises(ValueError, match="batch receipt integrity"):
        store.asof_frame(
            pd.to_datetime(["2026-11-07T16:00:00Z"]),
            source="provider", series=["CPI"])
    store.close()
