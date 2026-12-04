"""P38 challenger: source/time filters must not conceal vintage corruption."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import sqlite3

import pytest

from data_loader.receipts import receipt_sha256
from data_loader.vintages import VintageStore, VintageValue


def at(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def event(source="provider", revision="v1", value=100.0,
          observation="2026-11-04T16:00:00Z"):
    return VintageValue(
        kind="market", source=source, series="SPY",
        observation_time=at(observation),
        published_at=at("2026-11-05T12:00:00Z"),
        fetched_at=at("2026-11-05T13:00:00Z"),
        value=value, revision_ref=revision,
    )


def _store(tmp_path):
    db = VintageStore(tmp_path / "vintages.db",
                      clock=lambda: at("2026-11-06T16:00:00Z"))
    db.append(event(source="trusted-internal-fixture"))
    db._clock = lambda: at("2026-11-09T16:00:00Z")
    db.append(event(source="other-series-fixture"))
    return db


def rewrite_receipt(db, event_id, **fields):
    """A hostile SQLite editor can rehash an altered local metadata row."""
    db.conn.execute("DROP TRIGGER vintage_no_update")
    row = db.conn.execute(
        "SELECT * FROM vintage_values WHERE event_id=?", (event_id,)
    ).fetchone()
    data = dict(row)
    data.update(fields)
    if "payload" in fields:
        data["payload_sha256"] = sha256(data["payload"].encode()).hexdigest()
    data["receipt_sha256"] = receipt_sha256(
        kind="numeric_vintage",
        identity=[data["kind"], data["source"], data["series"],
                  data["observation_time"]],
        recorded_at=data["recorded_at"],
        payload_sha256=data["payload_sha256"],
    )
    for field in ("kind", "source", "series", "observation_time",
                  "recorded_at", "payload", "payload_sha256",
                  "receipt_sha256"):
        db.conn.execute(
            f"UPDATE vintage_values SET {field}=? WHERE event_id=?",
            (data[field], event_id))
    db.conn.commit()


def test_future_off_filter_damage_blocks_past_asof(tmp_path):
    db = _store(tmp_path)
    original = db.asof("2026-11-07T16:00:00Z",
                       source="trusted-internal-fixture")
    assert original["n_observations"] == 1
    # A damaged row is later than the cutoff AND excluded by source filter.
    db.conn.execute("DROP TRIGGER vintage_no_update")
    db.conn.execute(
        "UPDATE vintage_values SET payload=? WHERE source=?",
        ("not-json", "other-series-fixture"))
    db.conn.commit()
    with pytest.raises(ValueError, match="vintage receipt integrity"):
        db.asof("2026-11-07T16:00:00Z",
                source="trusted-internal-fixture")
    with pytest.raises(ValueError, match="vintage receipt integrity"):
        db.append(event("third-source", revision="v3"))
    db.close()


def test_metadata_rehashed_but_payload_identity_mismatch_is_detected(tmp_path):
    db = _store(tmp_path)
    other_id = db.conn.execute(
        "SELECT event_id FROM vintage_values WHERE source=?",
        ("other-series-fixture",)).fetchone()[0]
    # The self-consistent local SHA and receipt refer to a new source,
    # but the canonical payload still declares the old source.
    rewrite_receipt(db, other_id, source="forged-other-source")
    with pytest.raises(ValueError, match="vintage archive integrity"):
        db.asof("2026-11-07T16:00:00Z",
                source="trusted-internal-fixture")
    db.close()


def test_same_revision_duplicate_behind_valid_receipts_is_detected(tmp_path):
    db = _store(tmp_path)
    row = db.conn.execute(
        "SELECT * FROM vintage_values WHERE event_id=1").fetchone()
    late = "2026-11-10T16:00:00+00:00"
    copy_receipt = receipt_sha256(
        kind="numeric_vintage",
        identity=[row["kind"], row["source"], row["series"],
                  row["observation_time"]],
        recorded_at=late,
        payload_sha256=row["payload_sha256"])
    db.conn.execute(
        "INSERT INTO vintage_values("
        "kind,source,series,observation_time,recorded_at,payload,"
        "payload_sha256,receipt_sha256) VALUES(?,?,?,?,?,?,?,?)",
        (row["kind"], row["source"], row["series"], row["observation_time"],
         late, row["payload"], row["payload_sha256"], copy_receipt))
    db.conn.commit()
    with pytest.raises(ValueError, match="vintage archive integrity"):
        db.asof("2026-11-07T16:00:00Z")
    db.close()


def test_rehashed_middle_time_reversal_blocks_even_unrelated_append(tmp_path):
    db = _store(tmp_path)
    last_id = db.conn.execute(
        "SELECT MAX(event_id) FROM vintage_values").fetchone()[0]
    # Last row's source metadata/fetched time is legitimate at 11/05,
    # but backdating its recorded time before the first row (11/06)
    # violates append-only event-id chronology.
    rewrite_receipt(db, last_id, recorded_at="2026-11-05T15:00:00+00:00")
    db._clock = lambda: at("2026-11-11T16:00:00Z")
    with pytest.raises(ValueError, match="vintage archive integrity"):
        db.append(event("third-source", "v2"))
    with pytest.raises(ValueError, match="vintage archive integrity"):
        db.asof("2026-11-07T16:00:00Z")
    db.close()


def test_future_actual_observation_rejected_during_append(tmp_path):
    db = VintageStore(tmp_path / "future.db",
                      clock=lambda: at("2026-11-06T16:00:00Z"))
    with pytest.raises(ValueError, match="observation occurs after"):
        db.append(event(observation="2026-11-30T16:00:00Z"))
    assert db.asof("2026-11-07T16:00:00Z")["n_observations"] == 0
    db.close()


def test_valid_new_revision_and_time_filter_retain_historical_asof(tmp_path):
    db = _store(tmp_path)
    base = db.asof("2026-11-07T16:00:00Z",
                   source="trusted-internal-fixture")
    db._clock = lambda: at("2026-11-11T16:00:00Z")
    db.append(event(source="trusted-internal-fixture", revision="v2", value=101.2))
    assert db.asof("2026-11-07T16:00:00Z",
                   source="trusted-internal-fixture") == base
    later = db.asof("2026-11-12T16:00:00Z",
                    source="trusted-internal-fixture")
    assert later["observations"][0]["value"] == 101.2
    assert later["source_attestation"] == "unverified_ingested_store"
    db.close()
