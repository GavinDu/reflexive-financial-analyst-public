"""Load provider ``observation`` snapshots into ``VintageStore``.

This is the observation twin of :mod:`data_loader.providers.sync` (news).
Two modes, with different knowledge clocks:

* **Live sync** (:func:`sync_observations_to_store`) appends into an existing
  store using the store's own ingestion clock, the same clock every other
  import uses. A snapshot can only be synced after it was generated.
* **Replay store** (:func:`build_observation_replay_store`) builds a fresh
  store for a historical cutoff. Each snapshot is recorded at its own
  ``generated_at``, the earliest moment this pipeline could have known it, so
  ``VintageStore.asof`` answers "what was knowable then" for any time up to
  the cutoff. Snapshots generated after the cutoff are never read.

Correction and supersession rules
---------------------------------
* A correction is a new ``revision_ref`` for the same (kind, source, series,
  observation_time). The store keeps both versions; ``asof`` serves the one
  known at the query time, so a late correction never rewrites a replay.
* Reusing a ``revision_ref`` with a different value fails closed
  (``revision_conflict``).
* A superseded snapshot is still applied in a replay, because it was
  knowable before its replacement. Its replacement must restate or revise
  every observation it carried: the store cannot delete, so a silent
  retraction would keep serving the retracted value (``retraction_unsupported``).
* In a live store a snapshot that a synced snapshot already superseded is
  skipped, and a snapshot generated before the newest one already synced is
  refused (``late_snapshot_out_of_order``): appending it now would make its
  older revisions look newer than the corrections.

Every synced snapshot gets an append-only provenance receipt in the same
SQLite file (provider, dataset, snapshot, content digest, provider revision,
licence, knowledge clock, import batch), so a replayed value can be traced
back to the snapshot that delivered it. Re-running a sync is idempotent.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

from data_loader.receipts import receipt_sha256
from data_loader.vintages import VintageStore, VintageValue

from .contract import DataProvider, ProviderError, descriptor_for
from .schema import (
    DatasetDescriptor,
    RecordKind,
    Snapshot,
    SnapshotManifest,
    _aware_utc,
)

RECEIPT_SCHEMA = "rfa/provider-observation-sync/1"
LIVE_CLOCK = "rfa_ingestion"
REPLAY_CLOCK = "provider_snapshot_generated_at"

_RECEIPTS_SQL = """
CREATE TABLE IF NOT EXISTS provider_observation_syncs (
    provider_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    snapshot_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    receipt_sha256 TEXT NOT NULL,
    PRIMARY KEY (provider_id, dataset_id, snapshot_id)
);
CREATE TRIGGER IF NOT EXISTS provider_observation_syncs_no_update
BEFORE UPDATE ON provider_observation_syncs
BEGIN SELECT RAISE(ABORT,'provider sync receipts are append only'); END;
CREATE TRIGGER IF NOT EXISTS provider_observation_syncs_no_delete
BEFORE DELETE ON provider_observation_syncs
BEGIN SELECT RAISE(ABORT,'provider sync receipts are append only'); END;
"""


class ObservationSyncError(ProviderError):
    """A sync refused to write; ``code`` is a stable reason code."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass
class ObservationSyncReport:
    provider_id: str
    dataset_id: str
    mode: str
    knowledge_clock: str
    asof: str | None = None
    snapshots_listed: int = 0
    snapshots_synced: list[str] = field(default_factory=list)
    snapshots_already_synced: list[str] = field(default_factory=list)
    snapshots_skipped_superseded: list[str] = field(default_factory=list)
    partial_snapshots: list[str] = field(default_factory=list)
    observations_read: int = 0
    observations_inserted: int = 0
    observations_idempotent: int = 0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _canonical(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def records_sha256(records) -> str:
    """Digest of a snapshot's records in delivery order."""
    body = [r.model_dump(mode="json") for r in records]
    return sha256(_canonical(body).encode()).hexdigest()


def _key(value: VintageValue) -> tuple[str, str, str, str]:
    return (value.kind, value.source, value.series, value.observation_time.isoformat())


def _ensure_receipts(store: VintageStore) -> None:
    store.conn.executescript(_RECEIPTS_SQL)
    store.conn.commit()


def _receipt_payload(
    descriptor: DatasetDescriptor,
    manifest: SnapshotManifest,
    digest: str,
    batch: dict | None,
    clock: str,
    recorded_at: datetime,
) -> dict:
    return {
        "schema": RECEIPT_SCHEMA,
        "provider_id": manifest.provider_id,
        "dataset_id": manifest.dataset_id,
        "snapshot_id": manifest.snapshot_id,
        "generated_at": manifest.generated_at.isoformat(),
        "status": manifest.status.value,
        "content_sha256": manifest.content_sha256,
        "records_sha256": digest,
        "source_revision": manifest.source_revision,
        "supersedes": list(manifest.supersedes),
        "record_count": manifest.record_count,
        "license_id": descriptor.license_id,
        "visibility": descriptor.visibility.value,
        "redistribution_allowed": descriptor.redistribution_allowed,
        "knowledge_clock": clock,
        "recorded_at": recorded_at.isoformat(),
        "batch_sha256": batch["batch_sha256"] if batch else None,
        "n_inserted": batch["n_inserted"] if batch else 0,
        "n_idempotent": batch["n_idempotent"] if batch else 0,
    }


def _receipt_digest(payload: dict) -> str:
    return receipt_sha256(
        kind="provider_observation_sync",
        identity=[
            payload["provider_id"],
            payload["dataset_id"],
            payload["snapshot_id"],
        ],
        recorded_at=payload["recorded_at"],
        payload_sha256=sha256(_canonical(payload).encode()).hexdigest(),
    )


def sync_receipts(store: VintageStore, provider_id: str, dataset_id: str) -> list[dict]:
    """Verified provenance receipts of every snapshot synced into ``store``."""
    _ensure_receipts(store)
    rows = store.conn.execute(
        "SELECT payload, receipt_sha256 FROM provider_observation_syncs "
        "WHERE provider_id=? AND dataset_id=? ORDER BY rowid",
        (provider_id, dataset_id),
    ).fetchall()
    out = []
    for row in rows:
        payload = json.loads(row["payload"])
        if _receipt_digest(payload) != row["receipt_sha256"]:
            raise ObservationSyncError(
                "receipt_tampered",
                f"sync receipt for snapshot {payload.get('snapshot_id')!r} does not verify",
            )
        out.append(payload)
    return out


def _insert_receipt(store: VintageStore, payload: dict) -> None:
    store.conn.execute(
        "INSERT INTO provider_observation_syncs"
        "(provider_id, dataset_id, snapshot_id, payload, receipt_sha256) VALUES(?,?,?,?,?)",
        (
            payload["provider_id"],
            payload["dataset_id"],
            payload["snapshot_id"],
            _canonical(payload),
            _receipt_digest(payload),
        ),
    )
    store.conn.commit()


def _observation_descriptor(
    provider: DataProvider, dataset_id: str
) -> DatasetDescriptor:
    descriptor = descriptor_for(provider, dataset_id)
    if descriptor.record_kind is not RecordKind.OBSERVATION:
        raise ObservationSyncError(
            "wrong_record_kind",
            f"{dataset_id!r} holds {descriptor.record_kind.value} records, not observations",
        )
    return descriptor


def _read(
    provider: DataProvider, dataset_id: str, manifest: SnapshotManifest
) -> Snapshot:
    snapshot = provider.read_snapshot(dataset_id, manifest.snapshot_id)
    if snapshot.manifest != manifest:
        raise ObservationSyncError(
            "snapshot_tampered",
            f"snapshot {manifest.snapshot_id!r} changed between listing and reading",
        )
    # Snapshot validation already pins every record's fetch (and so its
    # publication) at or before generated_at.
    for i, record in enumerate(snapshot.records):
        if not isinstance(record, VintageValue):
            raise ObservationSyncError(
                "wrong_record_kind",
                f"record {i} of {manifest.snapshot_id!r} is not an observation",
            )
    return snapshot


def _superseded_by(known: list[SnapshotManifest]) -> dict[str, str]:
    """Map snapshot id -> id of the later snapshot that replaces it (as select_snapshots_asof)."""
    replaced: dict[str, str] = {}
    latest_for_window: dict[tuple[datetime, datetime], SnapshotManifest] = {}
    for manifest in known:
        for old in manifest.supersedes:
            replaced.setdefault(old, manifest.snapshot_id)
        if manifest.window is not None:
            previous = latest_for_window.get(manifest.window)
            if previous is not None:
                replaced.setdefault(previous.snapshot_id, manifest.snapshot_id)
            latest_for_window[manifest.window] = manifest
    return replaced


def _check_no_retraction(old: Snapshot, new: Snapshot) -> None:
    missing = {_key(r) for r in old.records} - {_key(r) for r in new.records}
    if missing:
        example = min(missing)
        raise ObservationSyncError(
            "retraction_unsupported",
            f"snapshot {new.manifest.snapshot_id!r} replaces {old.manifest.snapshot_id!r} but "
            f"drops {len(missing)} observation(s), e.g. {example}; the vintage store cannot "
            "retract values, so restate or revise them instead",
        )


def _apply(
    store: VintageStore,
    descriptor: DatasetDescriptor,
    snapshot: Snapshot,
    report: ObservationSyncReport,
    clock: str,
    recorded_at,
    *,
    require_complete: bool,
) -> None:
    manifest = snapshot.manifest
    if manifest.status.value != "complete":
        if require_complete:
            raise ObservationSyncError(
                "partial_snapshot_refused",
                f"snapshot {manifest.snapshot_id!r} is {manifest.status.value}",
            )
        report.partial_snapshots.append(manifest.snapshot_id)
    records = list(snapshot.records)
    report.observations_read += len(records)
    batch = None
    if records:
        try:
            batch = store.append_many(
                records, source_file_sha256=manifest.content_sha256
            )
        except ValueError as exc:
            code = (
                "revision_conflict"
                if "revision_ref conflicts" in str(exc)
                else "store_rejected"
            )
            raise ObservationSyncError(
                code, f"snapshot {manifest.snapshot_id!r}: {exc}"
            ) from exc
        report.observations_inserted += batch["n_inserted"]
        report.observations_idempotent += batch["n_idempotent"]
    _insert_receipt(
        store,
        _receipt_payload(
            descriptor, manifest, records_sha256(records), batch, clock, recorded_at()
        ),
    )
    report.snapshots_synced.append(manifest.snapshot_id)


def sync_observations_to_store(
    provider: DataProvider,
    dataset_id: str,
    store: VintageStore,
    *,
    since: datetime | str | None = None,
    require_complete: bool = False,
) -> ObservationSyncReport:
    """Append every new observation snapshot into a live store.

    The store's own ingestion clock is the trusted clock: it stamps the new
    revisions and refuses snapshots generated in its future.
    """
    descriptor = _observation_descriptor(provider, dataset_id)
    _ensure_receipts(store)
    clock_now = store._clock
    report = ObservationSyncReport(
        provider_id=provider.provider_id,
        dataset_id=dataset_id,
        mode="live",
        knowledge_clock=LIVE_CLOCK,
    )
    listed = sorted(
        provider.list_snapshots(dataset_id, since=since),
        key=lambda m: (m.generated_at, m.snapshot_id),
    )
    report.snapshots_listed = len(listed)
    prior = {
        r["snapshot_id"]: r
        for r in sync_receipts(store, provider.provider_id, dataset_id)
    }
    newest_synced = max(
        (_aware_utc(r["generated_at"], "generated_at") for r in prior.values()),
        default=None,
    )
    replaced = _superseded_by(listed)
    current = _aware_utc(clock_now(), "now")
    for manifest in listed:
        sid = manifest.snapshot_id
        if manifest.generated_at > current:
            raise ObservationSyncError(
                "snapshot_from_future",
                f"snapshot {sid!r} was generated after the sync clock",
            )
        if sid in prior:
            if prior[sid]["content_sha256"] != manifest.content_sha256:
                raise ObservationSyncError(
                    "snapshot_tampered",
                    f"snapshot {sid!r} differs from the copy already synced",
                )
            report.snapshots_already_synced.append(sid)
            continue
        if sid in replaced:
            report.snapshots_skipped_superseded.append(sid)
            continue
        if newest_synced is not None and manifest.generated_at < newest_synced:
            raise ObservationSyncError(
                "late_snapshot_out_of_order",
                f"snapshot {sid!r} predates a snapshot already synced; appending it now would "
                "make its older revisions look current. Rebuild a replay store instead.",
            )
        snapshot = _read(provider, dataset_id, manifest)
        old_id = next((o for o, n in replaced.items() if n == sid and o in prior), None)
        if old_id is not None:
            _check_no_retraction(
                _read_prior(provider, dataset_id, listed, old_id), snapshot
            )
        _apply(
            store,
            descriptor,
            snapshot,
            report,
            LIVE_CLOCK,
            clock_now,
            require_complete=require_complete,
        )
        newest_synced = manifest.generated_at
    return report


def _read_prior(provider, dataset_id, listed, snapshot_id) -> Snapshot:
    manifest = next(m for m in listed if m.snapshot_id == snapshot_id)
    return _read(provider, dataset_id, manifest)


def build_observation_replay_store(
    provider: DataProvider,
    dataset_id: str,
    path: str | Path,
    asof: datetime | str,
    *,
    require_complete: bool = False,
) -> tuple[VintageStore, ObservationSyncReport]:
    """Build a fresh store holding what was knowable up to ``asof``.

    The store's clock is each snapshot's ``generated_at`` while it is applied,
    and stays pinned at ``asof`` afterwards. Refuses a store that already holds
    observations or sync receipts.
    """
    cutoff = _aware_utc(asof, "asof")
    descriptor = _observation_descriptor(provider, dataset_id)
    knowledge = [cutoff]
    store = VintageStore(path, clock=lambda: knowledge[0])
    try:
        _ensure_receipts(store)
        used = store.conn.execute(
            "SELECT (SELECT COUNT(*) FROM vintage_values)"
            " + (SELECT COUNT(*) FROM provider_observation_syncs)"
        ).fetchone()[0]
        if used:
            raise ObservationSyncError(
                "replay_store_not_empty",
                "a replay needs an empty store; replaying into a store with newer revisions "
                "would make its current rows regress",
            )
        report = ObservationSyncReport(
            provider_id=provider.provider_id,
            dataset_id=dataset_id,
            mode="replay",
            knowledge_clock=REPLAY_CLOCK,
            asof=cutoff.isoformat(),
        )
        listed = list(provider.list_snapshots(dataset_id, until=cutoff))
        report.snapshots_listed = len(listed)
        known = sorted(
            (m for m in listed if m.generated_at <= cutoff),
            key=lambda m: (m.generated_at, m.snapshot_id),
        )
        replaced = _superseded_by(known)
        read: dict[str, Snapshot] = {}
        for manifest in known:
            snapshot = _read(provider, dataset_id, manifest)
            read[manifest.snapshot_id] = snapshot
            for old_id, new_id in replaced.items():
                if new_id == manifest.snapshot_id and old_id in read:
                    _check_no_retraction(read[old_id], snapshot)
            knowledge[0] = manifest.generated_at
            _apply(
                store,
                descriptor,
                snapshot,
                report,
                REPLAY_CLOCK,
                lambda: knowledge[0],
                require_complete=require_complete,
            )
        knowledge[0] = cutoff
        return store, report
    except BaseException:
        store.close()
        raise
