"""P41: all original imported numeric vintage members must remain provable."""
from datetime import UTC, datetime
import sqlite3

import pytest

from data_loader.vintages import VintageStore, VintageValue


def _at(stamp):
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def _event(series, ref, value):
    return VintageValue(
        kind="macro", source="audited-fixture-provider", series=series,
        observation_time=_at("2026-10-31T00:00:00Z"),
        published_at=_at("2026-11-04T13:00:00Z"),
        fetched_at=_at("2026-11-05T15:00:00Z"),
        value=value, revision_ref=ref, unit="index",
    )


def _batch(tmp_path):
    db = VintageStore(tmp_path / "proof.sqlite3",
                      clock=lambda: _at("2026-11-06T16:00:00Z"))
    events = [_event("CPI", "v1", 301.4),
              _event("PPI", "v1", 153.2)]
    report = db.append_many(events)
    return db, events, report


def test_ordered_batch_membership_is_transactional_and_idempotent(tmp_path):
    db, events, report = _batch(tmp_path)
    assert report["n_inserted"] == 2
    original = db.asof("2026-11-07T00:00:00Z")
    members = db.conn.execute(
        "SELECT ordinal,event_id,was_inserted FROM vintage_import_members "
        "ORDER BY ordinal").fetchall()
    assert [tuple(row) for row in members] == [(0, 1, 1), (1, 2, 1)]
    again = db.append_many(events)
    assert again["already_imported"] is True
    assert again["n_inserted"] == 0
    assert db.conn.execute(
        "SELECT COUNT(*) FROM vintage_import_members").fetchone()[0] == 2
    assert db.asof("2026-11-07T00:00:00Z") == original
    db.close()
    reopened = VintageStore(tmp_path / "proof.sqlite3")
    assert reopened.asof("2026-11-07T00:00:00Z") == original
    reopened.close()


def test_idempotent_new_batch_over_prior_standalone_revision_is_supported(tmp_path):
    db = VintageStore(tmp_path / "idempotent.db",
                      clock=lambda: _at("2026-11-06T16:00:00Z"))
    event = _event("CPI", "v1", 100.0)
    db.append(event)
    db._clock = lambda: _at("2026-11-07T16:00:00Z")
    receipt = db.append_many([event])
    assert receipt["n_rows"] == 1
    assert receipt["n_inserted"] == 0
    assert receipt["n_idempotent"] == 1
    row = db.conn.execute(
        "SELECT was_inserted,event_id FROM vintage_import_members"
    ).fetchone()
    assert tuple(row) == (0, 1)
    db.asof("2026-11-08T16:00:00Z")
    db.close()


@pytest.mark.parametrize("tamper", ["delete", "substitute", "swap", "status"])
def test_corrupt_batch_membership_rejected_even_with_valid_header(tmp_path, tamper):
    db, _events, report = _batch(tmp_path)
    original = db.asof("2026-11-07T00:00:00Z")
    db.conn.execute("DROP TRIGGER vintage_member_no_update")
    db.conn.execute("DROP TRIGGER vintage_member_no_delete")
    if tamper == "delete":
        db.conn.execute(
            "DELETE FROM vintage_import_members WHERE ordinal=1")
    elif tamper == "substitute":
        db.conn.execute(
            "UPDATE vintage_import_members SET event_id=1 WHERE ordinal=1")
    elif tamper == "swap":
        db.conn.execute(
            "UPDATE vintage_import_members SET ordinal=ordinal+10 WHERE ordinal=1")
    else:
        db.conn.execute(
            "UPDATE vintage_import_members SET was_inserted=0 WHERE ordinal=1")
    db.conn.commit()
    with pytest.raises(ValueError, match="vintage import membership integrity"):
        db.asof("2026-11-05T00:00:00Z", source="other-source")
    db._clock = lambda: _at("2026-11-08T00:00:00Z")
    with pytest.raises(ValueError, match="vintage import membership integrity"):
        db.append(_event("OTHER", "v1", 1.0))
    assert report["n_inserted"] == 2
    assert original["n_observations"] == 2
    db.close()


def test_new_batch_idempotent_references_original_row_without_false_insertion(tmp_path):
    db, events, _first = _batch(tmp_path)
    db._clock = lambda: _at("2026-11-07T16:00:00Z")
    report = db.append_many(list(reversed(events)))
    assert report["n_inserted"] == 0
    assert report["n_idempotent"] == 2
    db.asof("2026-11-08T00:00:00Z")
    rows = db.conn.execute(
        "SELECT was_inserted FROM vintage_import_members "
        "WHERE batch_sha256=? ORDER BY ordinal",
        (report["batch_sha256"],)).fetchall()
    assert [row[0] for row in rows] == [0, 0]
    db.close()


def test_existing_populated_batch_without_original_members_is_quarantined(tmp_path):
    db, _events, _report = _batch(tmp_path)
    db.conn.execute("DROP TRIGGER vintage_member_no_delete")
    db.conn.execute("DELETE FROM vintage_import_members")
    db.conn.commit()
    db.close()
    with pytest.raises(ValueError, match="quarantine and reimport"):
        VintageStore(tmp_path / "proof.sqlite3")


def test_legacy_batch_table_without_members_is_quarantined(tmp_path):
    path = tmp_path / "legacy.sqlite3"
    connection = sqlite3.connect(path)
    connection.execute(
        "CREATE TABLE vintage_import_batches ("
        "batch_sha256 TEXT PRIMARY KEY, source_file_sha256 TEXT, "
        "payload_sha256 TEXT, imported_at TEXT, n_rows INTEGER, "
        "n_inserted INTEGER, n_idempotent INTEGER, receipt_sha256 TEXT)")
    connection.execute(
        "INSERT INTO vintage_import_batches VALUES("
        "'a','b','c','2026-11-05T15:00:00+00:00',1,1,0,'d')")
    connection.commit()
    connection.close()
    with pytest.raises(ValueError, match="quarantine and reimport"):
        VintageStore(path)


def test_empty_legacy_archive_can_initialize_without_backfill(tmp_path):
    path = tmp_path / "blank.db"
    connection = sqlite3.connect(path)
    connection.execute(
        "CREATE TABLE vintage_import_batches ("
        "batch_sha256 TEXT PRIMARY KEY, source_file_sha256 TEXT, "
        "payload_sha256 TEXT, imported_at TEXT, n_rows INTEGER, "
        "n_inserted INTEGER, n_idempotent INTEGER, receipt_sha256 TEXT)")
    connection.commit()
    connection.close()
    db = VintageStore(path)
    assert db.asof("2026-11-07T00:00:00Z")["observations"] == []
    db.close()
