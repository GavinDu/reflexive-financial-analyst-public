"""Append-only, availability-aware numeric macro/market observation archive.

This module does NOT fetch data. A licensed source loader must supply each
original observation, release timestamp and revision. The actual ingestion
clock is supplied by this store; it cannot be backdated by a record.

Historical as-of queries only return versions the system really knew then.
The resulting snapshot hash proves *contents*, not truth of upstream source
timestamps or adjustment quality.
"""
from __future__ import annotations

import csv
import io
import json
import math
import sqlite3
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from data_loader.receipts import receipt_sha256


def _utc(v: datetime | str) -> datetime:
    d = datetime.fromisoformat(v) if isinstance(v, str) else v
    if not isinstance(d, datetime) or d.tzinfo is None:
        raise ValueError("observation and release times must contain UTC offset")
    return d.astimezone(UTC)


def _json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


class VintageValue(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["macro", "market"]
    source: str
    series: str
    observation_time: datetime
    published_at: datetime
    fetched_at: datetime
    value: float
    revision_ref: str
    unit: str = ""
    adjustment: str = "raw_unadjusted"

    @field_validator("observation_time", "published_at", "fetched_at", mode="before")
    @classmethod
    def tz_required(cls, value):
        return _utc(value)

    @field_validator("value")
    @classmethod
    def finite_value(cls, value):
        if not math.isfinite(value):
            raise ValueError("nonfinite vintage values cannot be audited")
        return value

    @field_validator("source", "series", "revision_ref")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("vintage source/series/revision must be nonempty")
        return value

    @model_validator(mode="after")
    def availability_is_consistent(self):
        if self.fetched_at < self.published_at:
            raise ValueError("vendor fetched_at cannot precede published_at")
        return self


_SCHEMA = """
CREATE TABLE IF NOT EXISTS vintage_values (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    source TEXT NOT NULL,
    series TEXT NOT NULL,
    observation_time TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    payload TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL,
    receipt_sha256 TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_vintages_series
ON vintage_values(kind,source,series,observation_time,event_id);
CREATE TRIGGER IF NOT EXISTS vintage_no_update
BEFORE UPDATE ON vintage_values
BEGIN SELECT RAISE(ABORT,'vintage history append only'); END;
CREATE TRIGGER IF NOT EXISTS vintage_no_delete
BEFORE DELETE ON vintage_values
BEGIN SELECT RAISE(ABORT,'vintage history append only'); END;
CREATE TABLE IF NOT EXISTS vintage_import_batches (
    batch_sha256 TEXT PRIMARY KEY,
    source_file_sha256 TEXT,
    payload_sha256 TEXT NOT NULL,
    imported_at TEXT NOT NULL,
    n_rows INTEGER NOT NULL,
    n_inserted INTEGER NOT NULL,
    n_idempotent INTEGER NOT NULL,
    receipt_sha256 TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS vintage_batch_no_update
BEFORE UPDATE ON vintage_import_batches
BEGIN SELECT RAISE(ABORT,'vintage import record append only'); END;
CREATE TRIGGER IF NOT EXISTS vintage_batch_no_delete
BEFORE DELETE ON vintage_import_batches
BEGIN SELECT RAISE(ABORT,'vintage import record append only'); END;
CREATE TABLE IF NOT EXISTS vintage_import_members (
    batch_sha256 TEXT NOT NULL,
    ordinal INTEGER NOT NULL CHECK(ordinal >= 0),
    event_id INTEGER NOT NULL,
    was_inserted INTEGER NOT NULL CHECK(was_inserted IN (0,1)),
    payload_sha256 TEXT NOT NULL,
    receipt_sha256 TEXT NOT NULL,
    PRIMARY KEY (batch_sha256,ordinal)
);
CREATE INDEX IF NOT EXISTS idx_vintage_member_event
ON vintage_import_members(event_id);
CREATE TRIGGER IF NOT EXISTS vintage_member_no_update
BEFORE UPDATE ON vintage_import_members
BEGIN SELECT RAISE(ABORT,'vintage member append only'); END;
CREATE TRIGGER IF NOT EXISTS vintage_member_no_delete
BEFORE DELETE ON vintage_import_members
BEGIN SELECT RAISE(ABORT,'vintage member append only'); END;
"""


class VintageStore:
    def __init__(self, path: str | Path, *, clock=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock or (lambda: datetime.now(UTC))
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        self.conn.commit()
        cols = {row[1] for row in self.conn.execute(
            "PRAGMA table_info(vintage_values)")}
        if "receipt_sha256" not in cols:
            if self.conn.execute(
                    "SELECT 1 FROM vintage_values LIMIT 1").fetchone():
                self.conn.close()
                raise ValueError(
                    "legacy vintage receipts lack time-bound checksums; "
                    "quarantine and reimport original source exports")
            self.conn.execute(
                "ALTER TABLE vintage_values ADD COLUMN receipt_sha256 TEXT")
            self.conn.commit()
        batch_columns = {row[1] for row in self.conn.execute(
            "PRAGMA table_info(vintage_import_batches)")}
        if "receipt_sha256" not in batch_columns:
            if self.conn.execute(
                    "SELECT 1 FROM vintage_import_batches LIMIT 1").fetchone():
                self.conn.close()
                raise ValueError(
                    "legacy import batch receipts lack time-bound checksums; "
                    "quarantine and reimport original source exports")
            self.conn.execute(
                "ALTER TABLE vintage_import_batches ADD COLUMN receipt_sha256 TEXT")
            self.conn.commit()
        # Never fabricate the original ordered import contents by reversing
        # current, potentially mutable vintage rows. Existing populated batch
        # archives without original member receipts must be re-imported from
        # externally retained source files.
        orphan = self.conn.execute(
            "SELECT b.batch_sha256 FROM vintage_import_batches b "
            "LEFT JOIN vintage_import_members m "
            "ON m.batch_sha256=b.batch_sha256 "
            "GROUP BY b.batch_sha256,b.n_rows "
            "HAVING COUNT(m.ordinal)!=b.n_rows LIMIT 1"
        ).fetchone()
        if orphan:
            self.conn.close()
            raise ValueError(
                "legacy vintage batch lacks original members; "
                "quarantine and reimport original source exports")

    @staticmethod
    def _verify_receipt(row: sqlite3.Row) -> None:
        body = row["payload"]
        digest = sha256(body.encode()).hexdigest()
        envelope = receipt_sha256(
            kind="numeric_vintage",
            identity=[row["kind"], row["source"], row["series"],
                      row["observation_time"]],
            recorded_at=row["recorded_at"],
            payload_sha256=row["payload_sha256"])
        if digest != row["payload_sha256"] or envelope != row["receipt_sha256"]:
            raise ValueError("vintage receipt integrity failure")

    @staticmethod
    def _batch_receipt(*, batch_sha: str, file_sha: str | None,
                       payload_sha: str, recorded_at: str,
                       n_rows: int, n_inserted: int, n_idempotent: int) -> str:
        return receipt_sha256(
            kind="numeric_import_batch",
            identity=[batch_sha, file_sha or "no_source_file",
                      payload_sha, str(n_rows), str(n_inserted),
                      str(n_idempotent)],
            recorded_at=recorded_at, payload_sha256=payload_sha)

    @classmethod
    def _verify_batch_receipt(cls, row: sqlite3.Row) -> None:
        """Locally bind batch chronology, counts, payload and source file hash.

        Local SHA is NOT vendor attestation, signed receipt or WORM custody.
        """
        try:
            count = row["n_rows"]
            inserted = row["n_inserted"]
            idempotent = row["n_idempotent"]
            recorded = row["imported_at"]
            file_sha = row["source_file_sha256"]
            if (type(count) is not int or type(inserted) is not int
                    or type(idempotent) is not int or count <= 0
                    or inserted < 0 or idempotent < 0
                    or inserted + idempotent != count
                    or (file_sha is not None and (
                        not isinstance(file_sha, str)
                        or len(file_sha) != 64
                        or any(ch not in "0123456789abcdef" for ch in file_sha)))
                    or _utc(recorded).isoformat() != recorded):
                raise ValueError("invalid import batch metadata")
            if cls._batch_receipt(
                    batch_sha=row["batch_sha256"], file_sha=file_sha,
                    payload_sha=row["payload_sha256"],
                    recorded_at=recorded, n_rows=count,
                    n_inserted=inserted, n_idempotent=idempotent
            ) != row["receipt_sha256"]:
                raise ValueError("batch checksum does not match metadata")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("vintage import batch receipt integrity failure") from exc

    def _assert_original_revision_in_tx(
            self, event: VintageValue, imported_at: datetime) -> None:
        """Check an exact replay's original revisions without adding new rows."""
        validated = VintageValue.model_validate(event.model_dump(mode="json"))
        key = (validated.kind, validated.source, validated.series,
               validated.observation_time.isoformat())
        expected = _json(validated.model_dump(mode="json"))
        rows = self.conn.execute(
            "SELECT * FROM vintage_values WHERE kind=? AND source=? "
            "AND series=? AND observation_time=? ORDER BY event_id", key).fetchall()
        matched = 0
        for row in rows:
            self._verify_receipt(row)
            stored = VintageValue.model_validate_json(row["payload"])
            stored_identity = (stored.kind, stored.source, stored.series,
                               stored.observation_time.isoformat())
            if stored_identity != key:
                raise ValueError("imported vintage identity changed")
            if stored.revision_ref == validated.revision_ref:
                if (row["payload"] != expected
                        or _utc(row["recorded_at"]) > imported_at):
                    raise ValueError("imported vintage revision changed or was replaced")
                matched += 1
        if matched != 1:
            raise ValueError("original imported vintage revision missing or duplicated")

    def _append_in_tx(self, event: VintageValue, ingested: datetime) -> tuple[int, bool]:
        """Insert one bitemporal version under caller's BEGIN IMMEDIATE lock.

        The same upstream revision reference cannot be reused for different
        value/release metadata. An exact retry returns its original event ID
        without creating an imaginary new publication or historical version.
        """
        if not isinstance(event, VintageValue):
            raise TypeError("vintage import requires validated VintageValue")
        # model_copy(update=...) bypasses Pydantic validators; validate at
        # the only place that can commit an observation or its revision.
        event = VintageValue.model_validate(event.model_dump(mode="json"))
        if event.fetched_at > ingested:
            raise ValueError("record claims fetched after trusted ingestion clock")
        if event.published_at > ingested:
            raise ValueError("record claims publication after trusted ingestion clock")
        if event.observation_time > ingested:
            raise ValueError("actual vintage observation occurs after ingestion clock")
        payload = event.model_dump(mode="json")
        canonical = _json(payload)
        key = (event.kind, event.source, event.series,
               event.observation_time.isoformat())
        existing = self.conn.execute(
            "SELECT * FROM vintage_values "
            "WHERE kind=? AND source=? AND series=? AND observation_time=? "
            "ORDER BY event_id ASC", key).fetchall()
        for prior in existing:
            self._verify_receipt(prior)
            previous = json.loads(prior["payload"])
            if previous.get("revision_ref") == event.revision_ref:
                if prior["payload"] != canonical:
                    raise ValueError("same vendor revision_ref conflicts with stored value")
                return int(prior["event_id"]), False
        digest = sha256(canonical.encode()).hexdigest()
        recorded = ingested.isoformat()
        receipt = receipt_sha256(
            kind="numeric_vintage", identity=list(key),
            recorded_at=recorded, payload_sha256=digest)
        row = self.conn.execute(
            "INSERT INTO vintage_values(kind,source,series,observation_time,"
            "recorded_at,payload,payload_sha256,receipt_sha256) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (*key, recorded, canonical, digest, receipt))
        return int(row.lastrowid), True

    def _check_clock_in_tx(self, ingested: datetime) -> None:
        # An unrelated/future or older historical row can be corrupt even
        # when the last vintage and batch checksums still look consistent.
        # Refuse all new appends until the WHOLE archive reconciles.
        self._verify_archive()
        # Imported batches can be all-idempotent and add no vintage rows.
        # Their own ingestion receipts must nevertheless advance the trust
        # boundary; otherwise a clock rollback can backfill fake historical
        # observations after a later batch was already acknowledged.
        latest_value = self.conn.execute(
            "SELECT * FROM vintage_values ORDER BY event_id DESC LIMIT 1"
        ).fetchone()
        latest_batch = self.conn.execute(
            "SELECT * FROM vintage_import_batches "
            "ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        if latest_value:
            self._verify_receipt(latest_value)
        if latest_batch:
            self._verify_batch_receipt(latest_batch)
        for record, field in ((latest_value, "recorded_at"),
                              (latest_batch, "imported_at")):
            if record and ingested < _utc(record[field]):
                raise ValueError(
                    "ingestion clock moved backward; version ordering unsafe")

    def append(self, event: VintageValue) -> int:
        """Atomic single-row append; exact retries are idempotent."""
        ingested = _utc(self._clock())
        try:
            self.conn.execute("BEGIN IMMEDIATE")
            self._check_clock_in_tx(ingested)
            event_id, _inserted = self._append_in_tx(event, ingested)
            self.conn.commit()
            return event_id
        except BaseException:
            self.conn.rollback()
            raise

    def append_many(self, events: list[VintageValue], *,
                    source_file_sha256: str | None = None) -> dict:
        """Atomically import a source-stamped provider export.

        No guessed release time, silent rewrite, or partial import is
        allowed. This validates syntax and chronology only; an upstream
        vendor/custodian must separately attest the metadata.
        """
        if not isinstance(events, list) or not events:
            raise ValueError("vintage import requires at least one record")
        if any(not isinstance(event, VintageValue) for event in events):
            raise TypeError("every vintage import row must be fully validated")
        if source_file_sha256 is not None and (
                len(source_file_sha256) != 64 or
                any(c not in "0123456789abcdef" for c in source_file_sha256)):
            raise ValueError("source file SHA-256 must be lowercase hexadecimal")
        data = [event.model_dump(mode="json") for event in events]
        payload_sha = sha256(_json(data).encode()).hexdigest()
        batch_sha = sha256(_json({
            "payload": payload_sha, "file": source_file_sha256,
        }).encode()).hexdigest()
        ingested = _utc(self._clock())
        try:
            self.conn.execute("BEGIN IMMEDIATE")
            self._check_clock_in_tx(ingested)
            prior = self.conn.execute(
                "SELECT * FROM vintage_import_batches WHERE batch_sha256=?",
                (batch_sha,)).fetchone()
            if prior:
                self._verify_batch_receipt(prior)
                if (prior["payload_sha256"] != payload_sha
                        or prior["source_file_sha256"] != source_file_sha256
                        or prior["n_rows"] != len(events)):
                    raise ValueError("import batch metadata does not match original")
                # Do not certify a missing/replaced observation, or silently
                # reinsert it with today's ingestion time on a retry.
                for event in events:
                    self._assert_original_revision_in_tx(
                        event, _utc(prior["imported_at"]))
                self.conn.commit()
                return {
                    "batch_sha256": batch_sha, "payload_sha256": payload_sha,
                    "source_file_sha256": source_file_sha256,
                    "recorded_at": prior["imported_at"],
                    "n_rows": prior["n_rows"], "n_inserted": 0,
                    "n_idempotent": len(events), "already_imported": True,
                    "source_truth_attested": False,
                    "broker_execution_allowed": False,
                }
            n_inserted = 0
            member_rows = []
            for ordinal, event in enumerate(events):
                event_id, inserted = self._append_in_tx(event, ingested)
                n_inserted += int(inserted)
                observation = self.conn.execute(
                    "SELECT payload_sha256,receipt_sha256 "
                    "FROM vintage_values WHERE event_id=?",
                    (event_id,)).fetchone()
                member_rows.append((
                    batch_sha, ordinal, event_id, int(inserted),
                    observation["payload_sha256"],
                    observation["receipt_sha256"],
                ))
            n_rows = len(events)
            n_idempotent = n_rows - n_inserted
            recorded = ingested.isoformat()
            receipt = self._batch_receipt(
                batch_sha=batch_sha, file_sha=source_file_sha256,
                payload_sha=payload_sha, recorded_at=recorded,
                n_rows=n_rows, n_inserted=n_inserted,
                n_idempotent=n_idempotent)
            self.conn.execute(
                "INSERT INTO vintage_import_batches"
                "(batch_sha256,source_file_sha256,payload_sha256,imported_at,"
                "n_rows,n_inserted,n_idempotent,receipt_sha256)"
                " VALUES(?,?,?,?,?,?,?,?)",
                (batch_sha, source_file_sha256, payload_sha, recorded,
                 n_rows, n_inserted, n_idempotent, receipt))
            self.conn.executemany(
                "INSERT INTO vintage_import_members("
                "batch_sha256,ordinal,event_id,was_inserted,"
                "payload_sha256,receipt_sha256) VALUES(?,?,?,?,?,?)",
                member_rows)
            self.conn.commit()
        except BaseException:
            self.conn.rollback()
            raise
        return {
            "batch_sha256": batch_sha, "payload_sha256": payload_sha,
            "source_file_sha256": source_file_sha256,
            "recorded_at": ingested.isoformat(),
            "n_rows": len(events), "n_inserted": n_inserted,
            "n_idempotent": len(events) - n_inserted,
            "already_imported": False, "source_truth_attested": False,
            "broker_execution_allowed": False,
        }

    def import_csv(self, path: str | Path) -> dict:
        """Import explicit upstream revision CSV with actual ingest time.

        Required headers: kind,source,series,observation_time,published_at,
        fetched_at,value,revision_ref. No calendar inference, release-time
        imputation, or adjustment backfill occurs.
        """
        file = Path(path)
        # Hash EXACTLY the bytes parsed. Reopening the source file after
        # parsing creates a modification race and a false provenance digest.
        raw = file.read_bytes()
        with io.StringIO(raw.decode("utf-8-sig"), newline="") as stream:
            reader = csv.DictReader(stream)
            required = {
                "kind", "source", "series", "observation_time",
                "published_at", "fetched_at", "value", "revision_ref",
            }
            headers = reader.fieldnames or []
            if (len(set(headers)) != len(headers)
                    or not required.issubset(headers)
                    or set(headers) - (required | {"unit", "adjustment"})):
                raise ValueError("vintage CSV requires explicit audited column headers")
            rows = []
            for row in reader:
                rows.append(VintageValue.model_validate({
                    key: value for key, value in row.items() if key and value is not None
                    and (key in required or value != "")
                }))
        return self.append_many(
            rows, source_file_sha256=sha256(raw).hexdigest())

    def _verify_import_archive(self) -> None:
        """Verify every batch's ordered, exact original row membership.

        The canonical batch payload checksum is reconstructed from the
        actual referenced immutable row payloads IN ORIGINAL EXPORT ORDER.
        Local receipts provide consistency, not vendor signatures or WORM.
        """
        for row in self.conn.execute(
                "SELECT * FROM vintage_import_batches ORDER BY rowid"):
            # Preserve the original batch-receipt diagnostic; membership
            # checks are a separate, stricter integrity contract.
            self._verify_batch_receipt(row)
            try:
                members = self.conn.execute(
                    "SELECT * FROM vintage_import_members "
                    "WHERE batch_sha256=? ORDER BY ordinal",
                    (row["batch_sha256"],)).fetchall()
                if (len(members) != row["n_rows"]
                        or sum(member["was_inserted"] for member in members)
                        != row["n_inserted"]):
                    raise ValueError("batch membership counts differ")
                seen_new: set[int] = set()
                reconstructed = []
                for ordinal, member in enumerate(members):
                    if (member["ordinal"] != ordinal
                            or type(member["was_inserted"]) is not int
                            or member["was_inserted"] not in (0, 1)):
                        raise ValueError("batch member order/status changed")
                    original = self.conn.execute(
                        "SELECT * FROM vintage_values WHERE event_id=?",
                        (member["event_id"],)).fetchone()
                    if original is None:
                        raise ValueError(
                            "original imported vintage revision missing or duplicated")
                    self._verify_receipt(original)
                    if (member["payload_sha256"] != original["payload_sha256"]
                            or member["receipt_sha256"] != original["receipt_sha256"]
                            or _utc(original["recorded_at"]) >
                            _utc(row["imported_at"])):
                        raise ValueError("batch member receipt/clock mismatch")
                    if member["was_inserted"]:
                        if (member["event_id"] in seen_new
                                or original["recorded_at"] != row["imported_at"]):
                            raise ValueError("original imported row not unique or current")
                        seen_new.add(member["event_id"])
                    reconstructed.append(json.loads(original["payload"]))
                canonical_payload_sha = sha256(
                    _json(reconstructed).encode()).hexdigest()
                canonical_batch_sha = sha256(_json({
                    "payload": canonical_payload_sha,
                    "file": row["source_file_sha256"],
                }).encode()).hexdigest()
                if (canonical_payload_sha != row["payload_sha256"]
                        or canonical_batch_sha != row["batch_sha256"]):
                    raise ValueError("batch digest does not match all original rows")
            except (TypeError, ValueError, OverflowError) as exc:
                if str(exc).startswith("original imported vintage revision missing"):
                    raise
                raise ValueError("vintage import membership integrity failure") from exc
        unmatched = self.conn.execute(
            "SELECT 1 FROM vintage_import_members m "
            "LEFT JOIN vintage_import_batches b "
            "ON m.batch_sha256=b.batch_sha256 "
            "WHERE b.batch_sha256 IS NULL LIMIT 1"
        ).fetchone()
        if unmatched:
            raise ValueError("vintage import membership integrity failure")

    def _verify_archive(self) -> None:
        """Verify all locally persisted vintages BEFORE filtering by as-of.

        Source and original recording times are not externally attested.
        The local hash is not a WORM signature against privileged rewrites.
        """
        self._verify_import_archive()
        latest: datetime | None = None
        revisions: set[tuple[str, str, str, str, str]] = set()
        for row in self.conn.execute(
                "SELECT * FROM vintage_values ORDER BY event_id ASC"):
            # Preserve the public receipt-integrity refusal contract even
            # when a damaged row is hidden by a requested as-of filter.
            try:
                self._verify_receipt(row)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("vintage receipt integrity failure") from exc
            try:
                recorded = row["recorded_at"]
                when = _utc(recorded)
                if not isinstance(recorded, str) or when.isoformat() != recorded:
                    raise ValueError("noncanonical recorded-at time")
                value = VintageValue.model_validate_json(row["payload"])
                canonical = _json(value.model_dump(mode="json"))
                identity = (value.kind, value.source, value.series,
                            value.observation_time.isoformat())
                if (row["payload"] != canonical
                        or identity != (row["kind"], row["source"],
                                        row["series"], row["observation_time"])
                        or value.observation_time > when
                        or value.published_at > when
                        or value.fetched_at > when):
                    raise ValueError("vintage row, availability or payload disagrees")
                if latest is not None and when < latest:
                    raise ValueError("vintage event IDs reverse ingestion chronology")
                revision = (*identity, value.revision_ref)
                if revision in revisions:
                    raise ValueError("same source revision occurs more than once")
                revisions.add(revision)
                latest = when
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("vintage archive integrity failure") from exc

    def asof(self, cutoff: str | datetime, *,
             kind: Literal["macro", "market"] | None = None,
             source: str | None = None,
             series: str | None = None) -> dict:
        at = _utc(cutoff)
        # A damaged future or off-filter revision must never be hidden by a
        # retrospective cutoff or a series/source predicate.
        self._verify_archive()
        constraints = []
        params = []
        for field, value in (("kind", kind), ("source", source), ("series", series)):
            if value is not None:
                constraints.append(f"{field}=?")
                params.append(value)
        where = " WHERE " + " AND ".join(constraints) if constraints else ""
        rows = self.conn.execute(
            "SELECT * FROM vintage_values" + where +
            " ORDER BY event_id ASC", params).fetchall()
        selected: dict[tuple[str, str, str, str], dict] = {}
        for row in rows:
            # A local payload digest does not cover the first-known time.
            # Verify the full observation receipt before as-of eligibility.
            self._verify_receipt(row)
            when = _utc(row["recorded_at"])
            if when > at:
                continue
            body = row["payload"]
            value = VintageValue.model_validate_json(body)
            if value.published_at > at or value.fetched_at > at or value.observation_time > at:
                continue
            key = (value.kind, value.source, value.series,
                   value.observation_time.isoformat())
            if key != (row["kind"], row["source"], row["series"],
                       row["observation_time"]):
                raise ValueError("vintage observation receipt identity mismatch")
            selected[key] = {
                "event_id": row["event_id"],
                "recorded_at": when.isoformat(),
                "first_usable_at": max(when, value.published_at,
                                        value.fetched_at).isoformat(),
                **value.model_dump(mode="json"),
            }
        observations = [selected[k] for k in sorted(selected)]
        snapshot = {"schema": "rfa/vintages-snapshot/1",
                    "asof": at.isoformat(), "observations": observations,
                    "n_observations": len(observations),
                    "source_attestation": "unverified_ingested_store"}
        snapshot["snapshot_sha256"] = sha256(_json(snapshot).encode()).hexdigest()
        return snapshot

    def asof_frame(self, decision_times, *, source: str,
                   series: list[str]):
        """Build PIT macro features for *each explicitly timestamped* bar.

        This reference implementation intentionally queries the revisions at
        each observation time, not today's latest revision. A production
        bulk materializer must preserve identical semantics. No fabricated
        daily release lag or timezone-naive exchange-close assumption.
        """
        index = pd.DatetimeIndex(decision_times)
        if (not source or not series or len(set(series)) != len(series)
                or index.tz is None or index.hasnans
                or not index.is_unique or not index.is_monotonic_increasing):
            raise ValueError("PIT frame requires sorted unique timezone-aware cutoffs")
        rows = []
        for instant in index:
            snap = self.asof(instant.to_pydatetime(), kind="macro", source=source)
            values = {}
            for name in series:
                eligible = [item for item in snap["observations"]
                            if item["series"] == name]
                most_recent = max(eligible, key=lambda item: item["observation_time"]) \
                    if eligible else None
                values[name] = most_recent["value"] if most_recent else float("nan")
            rows.append(values)
        frame = pd.DataFrame(rows, index=index, columns=series, dtype=float)
        frame.attrs["source"] = source
        frame.attrs["point_in_time_method"] = "revision_aware_recorded_asof"
        frame.attrs["source_truth_attested"] = False
        return frame

    def close(self) -> None:
        self.conn.close()
