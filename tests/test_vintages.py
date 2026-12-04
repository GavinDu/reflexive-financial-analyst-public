"""Adversarial revisions/ingestion tests for numeric market/macro PIT store."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import sqlite3

import pytest

from data_loader.vintages import VintageStore, VintageValue
from rfa.vintages import apply as vintage_adapter


def _at(date):
    return datetime.fromisoformat(date.replace("Z", "+00:00"))


def _sample(value: float, revision: str = "first"):
    return VintageValue(
        kind="macro", source="release-provider", series="CPI",
        observation_time=_at("2026-10-31T00:00:00Z"),
        published_at=_at("2026-11-04T13:00:00Z"),
        fetched_at=_at("2026-11-05T15:00:00Z"),
        value=value, revision_ref=revision, unit="index",
    )


def test_future_publication_and_late_ingest_never_leak_into_prior_asof(tmp_path):
    path = tmp_path / "vintages.sqlite3"
    db = VintageStore(path, clock=lambda: _at("2026-11-06T16:00:00Z"))
    db.append(_sample(301.4))
    assert db.asof("2026-11-04T20:00:00Z")["observations"] == []
    assert db.asof("2026-11-05T20:00:00Z")["observations"] == []
    first = db.asof("2026-11-07T20:00:00Z")
    assert first["observations"][0]["value"] == pytest.approx(301.4)
    assert first["observations"][0]["first_usable_at"] == "2026-11-06T16:00:00+00:00"
    db.close()


def test_revised_macro_value_preserves_old_asof_and_hash(tmp_path):
    path = tmp_path / "vintages.sqlite3"
    db = VintageStore(path, clock=lambda: _at("2026-11-06T16:00:00Z"))
    db.append(_sample(301.4))
    before = db.asof("2026-11-07T14:00:00Z")
    db._clock = lambda: _at("2026-11-09T15:00:00Z")
    db.append(_sample(302.1, "revision-2"))
    still_old = db.asof("2026-11-07T14:00:00Z")
    newer = db.asof("2026-11-10T15:00:00Z")
    assert still_old == before
    assert newer["observations"][0]["value"] == pytest.approx(302.1)
    assert newer["snapshot_sha256"] != before["snapshot_sha256"]
    with pytest.raises(sqlite3.IntegrityError):
        db.conn.execute("UPDATE vintage_values SET payload='tampered'")
    db.close()


def test_store_rejects_bogus_future_ingestion_and_clock_rollback(tmp_path):
    db = VintageStore(tmp_path / "v.sqlite3",
                      clock=lambda: _at("2026-11-05T12:00:00Z"))
    with pytest.raises(ValueError, match="fetched after"):
        db.append(_sample(1.0))
    db._clock = lambda: _at("2026-11-06T16:00:00Z")
    db.append(_sample(1.0))
    db._clock = lambda: _at("2026-11-05T22:00:00Z")
    with pytest.raises(ValueError, match="backward"):
        db.append(_sample(2.0))
    db.close()


def test_rfa_vintage_adapter_does_not_authorize_research_ideas(tmp_path):
    path = tmp_path / "v.sqlite3"
    db = VintageStore(path, clock=lambda: _at("2026-11-06T16:00:00Z"))
    db.append(_sample(303.0))
    db.close()
    doc = {"schema": "rfa/1", "asof": "2026-11-07T12:00:00Z"}
    answer = vintage_adapter(doc, db_path=path)
    out = answer["vintages"]
    assert out["snapshot"]["n_observations"] == 1
    assert out["snapshot"]["snapshot_sha256"]
    assert out["broker_execution_allowed"] is False
    assert out["source_truth_attested"] is False
    with pytest.raises(ValueError, match="UTC offset"):
        vintage_adapter(dict(doc, asof="2026-11-07"), db_path=path)
    with pytest.raises(ValueError, match="missing"):
        vintage_adapter(doc, db_path=tmp_path / "not-found.db")


def test_intraday_pit_macro_feature_uses_each_bar_version(tmp_path):
    import pandas as pd

    db = VintageStore(tmp_path / "macro.sqlite3",
                      clock=lambda: _at("2026-11-06T16:00:00Z"))
    db.append(_sample(301.4))
    db._clock = lambda: _at("2026-11-09T15:00:00Z")
    db.append(_sample(302.1, "revised"))
    index = pd.to_datetime(["2026-11-05T21:00:00Z",
                            "2026-11-07T21:00:00Z",
                            "2026-11-10T21:00:00Z"])
    features = db.asof_frame(index, source="release-provider", series=["CPI"])
    assert pd.isna(features.iloc[0, 0])
    assert features.iloc[1, 0] == pytest.approx(301.4)
    assert features.iloc[2, 0] == pytest.approx(302.1)
    assert features.attrs["source_truth_attested"] is False
    with pytest.raises(ValueError, match="timezone-aware"):
        db.asof_frame(index.tz_localize(None),
                      source="release-provider", series=["CPI"])
    db.close()


def test_vintage_cli_replays_historical_asof_without_network(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    path = tmp_path / "vintage-cli.sqlite3"
    db = VintageStore(path, clock=lambda: _at("2026-11-06T16:00:00Z"))
    db.append(_sample(301.4))
    db.close()
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "scripts/rfa-vintages",
         "--db", str(path), "--kind", "macro"],
        cwd=root, text=True, input=json.dumps({
            "schema": "rfa/1", "asof": "2026-11-07T16:00:00Z"
        }), capture_output=True, check=True)
    out = json.loads(result.stdout)
    assert out["vintages"]["snapshot"]["observations"][0]["value"] == 301.4
    assert out["vintages"]["broker_execution_allowed"] is False


def _export_csv(path, *, value=301.4, revision="v1",
                published="2026-11-04T13:00:00Z",
                fetched="2026-11-05T15:00:00Z"):
    path.write_text(
        "kind,source,series,observation_time,published_at,fetched_at,value,revision_ref,unit\n"
        "macro,provider-export,CPI,2026-10-31T00:00:00Z,"
        f"{published},{fetched},{value},{revision},index\n"
    )
    return path


def test_provider_import_is_atomic_and_exact_csv_retry_idempotent(tmp_path):
    from hashlib import sha256

    csvfile = _export_csv(tmp_path / "provider.csv")
    raw = csvfile.read_bytes()
    store = VintageStore(tmp_path / "batch.sqlite3",
                         clock=lambda: _at("2026-11-06T16:00:00Z"))
    report = store.import_csv(csvfile)
    assert report["n_rows"] == 1
    assert report["n_inserted"] == 1
    assert report["n_idempotent"] == 0
    assert report["source_file_sha256"] == sha256(raw).hexdigest()
    assert report["source_truth_attested"] is False
    assert store.asof("2026-11-05T17:00:00Z")["n_observations"] == 0
    assert store.asof("2026-11-07T17:00:00Z")["n_observations"] == 1
    original = store.asof("2026-11-07T17:00:00Z")
    again = store.import_csv(csvfile)
    assert again["already_imported"] is True
    assert again["n_inserted"] == 0
    assert store.asof("2026-11-07T17:00:00Z") == original
    store.close()


def test_conflicting_vendor_revision_rolls_back_whole_import(tmp_path):
    csvfile = tmp_path / "conflicts.csv"
    csvfile.write_text(
        "kind,source,series,observation_time,published_at,fetched_at,value,revision_ref\n"
        "macro,provider-export,CPI,2026-10-31T00:00:00Z,"
        "2026-11-04T13:00:00Z,2026-11-05T15:00:00Z,301.4,v1\n"
        "macro,provider-export,CPI,2026-10-31T00:00:00Z,"
        "2026-11-04T13:00:00Z,2026-11-05T15:00:00Z,302.1,v1\n"
    )
    store = VintageStore(tmp_path / "batch.sqlite3",
                         clock=lambda: _at("2026-11-06T16:00:00Z"))
    with pytest.raises(ValueError, match="revision_ref conflicts"):
        store.import_csv(csvfile)
    assert store.asof("2026-11-07T00:00:00Z")["n_observations"] == 0
    assert store.conn.execute(
        "SELECT COUNT(*) FROM vintage_import_batches").fetchone()[0] == 0
    store.close()


def test_revisions_from_second_export_do_not_leak_into_first_asof(tmp_path):
    base = _export_csv(tmp_path / "first.csv")
    store = VintageStore(tmp_path / "batch.sqlite3",
                         clock=lambda: _at("2026-11-06T16:00:00Z"))
    store.import_csv(base)
    original = store.asof("2026-11-07T00:00:00Z")
    revised = _export_csv(
        tmp_path / "revision.csv", value=302.1, revision="v2",
        published="2026-11-08T13:00:00Z",
        fetched="2026-11-09T14:00:00Z")
    store._clock = lambda: _at("2026-11-09T16:00:00Z")
    store.import_csv(revised)
    assert store.asof("2026-11-07T00:00:00Z") == original
    assert store.asof("2026-11-10T00:00:00Z")["observations"][0]["value"] == pytest.approx(302.1)
    with pytest.raises(sqlite3.IntegrityError):
        store.conn.execute(
            "DELETE FROM vintage_import_batches")
    store.close()


def test_vintage_import_cli_records_current_ingest_not_backdated(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    csvfile = _export_csv(tmp_path / "import.csv")
    database = tmp_path / "vintage.db"
    cmd = [sys.executable, "scripts/rfa-vintage-import",
           "--db", str(database), "--provider-csv", str(csvfile)]
    proc = subprocess.run(
        cmd, cwd=Path(__file__).resolve().parents[1],
        input=json.dumps({"schema": "rfa/1"}),
        text=True, capture_output=True, check=True)
    report = json.loads(proc.stdout)["vintage_import"]
    assert report["n_inserted"] == 1
    assert report["production_pit_verified"] is False
    assert report["broker_execution_allowed"] is False
    assert report["source_truth_attested"] is False
    again = subprocess.run(
        cmd, cwd=Path(__file__).resolve().parents[1],
        input=json.dumps({"schema": "rfa/1"}),
        text=True, capture_output=True, check=True)
    assert json.loads(again.stdout)["vintage_import"]["already_imported"] is True


def test_vintage_clock_cannot_backdate_after_idempotent_batch_receipt(tmp_path):
    store = VintageStore(tmp_path / "clock.sqlite3",
                         clock=lambda: _at("2026-11-06T16:00:00Z"))
    original = _sample(301.4)
    store.append(original)
    # A later provider-import receipt can contain only an already known
    # revision, so it creates no fresh vintage_values rows.
    store._clock = lambda: _at("2026-11-12T16:00:00Z")
    batch = store.append_many([original])
    assert batch["n_inserted"] == 0
    historical = store.asof("2026-11-10T16:00:00Z")
    store._clock = lambda: _at("2026-11-09T16:00:00Z")
    with pytest.raises(ValueError, match="clock moved backward"):
        store.append(_sample(999.0, "fake-retroactive-vintage"))
    assert store.asof("2026-11-10T16:00:00Z") == historical
    store.close()


def test_typed_vintage_copy_cannot_bypass_source_schema_validation(tmp_path):
    store = VintageStore(tmp_path / "typed.sqlite3",
                         clock=lambda: _at("2026-11-06T16:00:00Z"))
    invalid = _sample(301.4).model_copy(update={"kind": "market_executable"})
    with pytest.raises(ValueError, match="Input should be"):
        store.append(invalid)
    with pytest.raises(ValueError, match="Input should be"):
        store.append_many([invalid])
    assert store.asof("2026-11-07T16:00:00Z")["n_observations"] == 0
    store.close()



def test_vintage_receipt_timestamp_and_identity_are_cryptographically_bound(tmp_path):
    store = VintageStore(tmp_path / "bound.db",
                         clock=lambda: _at("2026-11-06T16:00:00Z"))
    event = _sample(301.4)
    store.append(event)
    assert store.asof("2026-11-07T15:00:00Z")["n_observations"] == 1
    store.conn.execute("DROP TRIGGER vintage_no_update")
    store.conn.execute(
        "UPDATE vintage_values SET recorded_at=?",
        ("2026-11-04T13:00:00+00:00",))
    store.conn.commit()
    with pytest.raises(ValueError, match="vintage receipt integrity"):
        store.asof("2026-11-07T15:00:00Z")
    with pytest.raises(ValueError, match="vintage receipt integrity"):
        store.append(event)
    store.close()


def test_legacy_vintage_receipts_without_timestamp_binding_are_quarantined(tmp_path):
    db = tmp_path / "unbound.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE vintage_values (event_id INTEGER PRIMARY KEY, "
        "kind TEXT, source TEXT, series TEXT, observation_time TEXT, "
        "recorded_at TEXT, payload TEXT, payload_sha256 TEXT)")
    conn.execute(
        "INSERT INTO vintage_values VALUES "
        "(1,'macro','provider','CPI','2026-10-31T00:00:00+00:00',"
        "'2026-11-05T15:00:00+00:00','{}','hash')")
    conn.commit()
    conn.close()
    with pytest.raises(ValueError, match="quarantine and reimport"):
        VintageStore(db)
