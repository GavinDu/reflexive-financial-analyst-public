"""Provider observation snapshots -> VintageStore (issue #109).

Synthetic, in-memory provider only; nothing touches the network or a real
provider.
"""

import hashlib
import json
from datetime import UTC, datetime

import pytest

from data_loader.providers import (
    DatasetDescriptor,
    ProviderError,
    Snapshot,
    SnapshotManifest,
)
from data_loader.providers.cli import main as cli_main
from data_loader.providers.observation_sync import (
    REPLAY_CLOCK,
    ObservationSyncError,
    build_observation_replay_store,
    sync_observations_to_store,
    sync_receipts,
)
from data_loader.vintages import VintageStore, VintageValue


def _utc(text: str) -> datetime:
    return datetime.fromisoformat(text).astimezone(UTC)


def _obs(
    day: int, value: float, rev: str = "r1", series: str = "px.close"
) -> VintageValue:
    return VintageValue(
        kind="market",
        source="synthetic-vendor",
        series=series,
        observation_time=f"2026-12-0{day}T21:00:00Z",
        published_at=f"2026-12-0{day}T21:30:00Z",
        fetched_at=f"2026-12-0{day}T22:00:00Z",
        value=value,
        revision_ref=rev,
    )


class MemoryProvider:
    provider_id = "synthetic-prices"

    def __init__(
        self, *, license_id: str = "synthetic-test-only", kind: str = "observation"
    ):
        self.descriptor = DatasetDescriptor(
            provider_id=self.provider_id,
            dataset_id="closes",
            record_kind=kind,
            record_schema_version=1,
            title="Synthetic closes",
            license_id=license_id,
        )
        self.snaps: dict[str, Snapshot] = {}
        self.swap: dict[str, SnapshotManifest] = {}

    def add(
        self,
        sid,
        generated_at,
        records,
        *,
        status="complete",
        supersedes=(),
        revision=None,
    ):
        body = json.dumps([r.model_dump(mode="json") for r in records], sort_keys=True)
        manifest = SnapshotManifest(
            provider_id=self.provider_id,
            dataset_id="closes",
            snapshot_id=sid,
            generated_at=generated_at,
            status=status if records else "empty",
            record_count=len(records),
            content_sha256=hashlib.sha256(body.encode()).hexdigest(),
            supersedes=tuple(supersedes),
            source_revision=revision,
        )
        self.snaps[sid] = Snapshot(
            descriptor=self.descriptor, manifest=manifest, records=tuple(records)
        )
        return manifest

    def datasets(self):
        return (self.descriptor,)

    def list_snapshots(self, dataset_id, *, since=None, until=None):
        out = [s.manifest for s in self.snaps.values()]
        if since is not None:
            out = [m for m in out if m.generated_at >= _utc(str(since))]
        if until is not None:
            out = [m for m in out if m.generated_at <= _utc(str(until))]
        return [self.swap.get(m.snapshot_id, m) for m in out]

    def read_snapshot(self, dataset_id, snapshot_id):
        if snapshot_id not in self.snaps:
            raise ProviderError(snapshot_id)
        return self.snaps[snapshot_id]


class Clock:
    def __init__(self, text: str):
        self.now = _utc(text)

    def __call__(self):
        return self.now


_OPEN: list[VintageStore] = []


@pytest.fixture(autouse=True)
def _close_stores():
    yield
    while _OPEN:
        _OPEN.pop().close()


def _store(path, clock=None) -> VintageStore:
    store = VintageStore(path, clock=clock)
    _OPEN.append(store)
    return store


def _replay(*args, **kwargs):
    store, report = build_observation_replay_store(*args, **kwargs)
    _OPEN.append(store)
    return store, report


def _values(store, cutoff):
    return {
        (o["series"], o["observation_time"][:10]): o["value"]
        for o in store.asof(cutoff)["observations"]
    }


def _two_days():
    provider = MemoryProvider()
    provider.add("d1", "2026-12-01T23:00:00Z", [_obs(1, 100.0)], revision="abc1")
    provider.add("d2", "2026-12-02T23:00:00Z", [_obs(2, 101.0)], revision="abc2")
    return provider


# -- live sync -----------------------------------------------------------------


def test_live_sync_is_idempotent_and_records_provenance(tmp_path):
    provider = _two_days()
    clock = Clock("2026-12-03T08:00:00Z")
    store = _store(tmp_path / "v.sqlite", clock=clock)
    first = sync_observations_to_store(provider, "closes", store)
    assert first.snapshots_synced == ["d1", "d2"]
    assert first.observations_inserted == 2
    rows = store.conn.execute("SELECT COUNT(*) FROM vintage_values").fetchone()[0]

    clock.now = _utc("2026-12-03T09:00:00Z")
    again = sync_observations_to_store(provider, "closes", store)
    assert again.snapshots_synced == []
    assert again.snapshots_already_synced == ["d1", "d2"]
    assert (
        store.conn.execute("SELECT COUNT(*) FROM vintage_values").fetchone()[0] == rows
    )

    receipts = sync_receipts(store, "synthetic-prices", "closes")
    assert [r["snapshot_id"] for r in receipts] == ["d1", "d2"]
    assert receipts[0]["source_revision"] == "abc1"
    assert receipts[0]["license_id"] == "synthetic-test-only"
    assert receipts[0]["knowledge_clock"] == "rfa_ingestion"
    assert receipts[0]["batch_sha256"]
    # Live values become knowable at the store's ingestion time, not before.
    assert _values(store, "2026-12-03T07:59:59Z") == {}
    assert _values(store, "2026-12-03T08:00:00Z") == {
        ("px.close", "2026-12-01"): 100.0,
        ("px.close", "2026-12-02"): 101.0,
    }


def test_wrong_record_kind_is_refused(tmp_path):
    provider = MemoryProvider(kind="news_event")
    store = _store(tmp_path / "v.sqlite")
    with pytest.raises(ObservationSyncError) as err:
        sync_observations_to_store(provider, "closes", store)
    assert err.value.code == "wrong_record_kind"


def test_late_correction_appends_a_revision_without_rewriting_history(tmp_path):
    provider = _two_days()
    clock = Clock("2026-12-03T08:00:00Z")
    store = _store(tmp_path / "v.sqlite", clock=clock)
    sync_observations_to_store(provider, "closes", store)

    provider.add("d1-fix", "2026-12-04T23:00:00Z", [_obs(1, 99.5, rev="r2")])
    clock.now = _utc("2026-12-05T08:00:00Z")
    report = sync_observations_to_store(provider, "closes", store)
    assert report.snapshots_synced == ["d1-fix"]
    assert _values(store, "2026-12-04T00:00:00Z")[("px.close", "2026-12-01")] == 100.0
    assert _values(store, "2026-12-05T08:00:00Z")[("px.close", "2026-12-01")] == 99.5


def test_reused_revision_ref_with_a_new_value_fails_closed(tmp_path):
    provider = _two_days()
    clock = Clock("2026-12-03T08:00:00Z")
    store = _store(tmp_path / "v.sqlite", clock=clock)
    sync_observations_to_store(provider, "closes", store)
    provider.add("d1-bad", "2026-12-04T23:00:00Z", [_obs(1, 98.0, rev="r1")])
    clock.now = _utc("2026-12-05T08:00:00Z")
    with pytest.raises(ObservationSyncError) as err:
        sync_observations_to_store(provider, "closes", store)
    assert err.value.code == "revision_conflict"
    assert [
        r["snapshot_id"] for r in sync_receipts(store, "synthetic-prices", "closes")
    ] == [
        "d1",
        "d2",
    ]


def test_snapshot_from_the_future_is_refused(tmp_path):
    provider = _two_days()
    store = _store(tmp_path / "v.sqlite", clock=Clock("2026-12-02T08:00:00Z"))
    with pytest.raises(ObservationSyncError) as err:
        sync_observations_to_store(provider, "closes", store)
    assert err.value.code == "snapshot_from_future"


def test_late_out_of_order_snapshot_is_refused_in_a_live_store(tmp_path):
    provider = MemoryProvider()
    provider.add("d2", "2026-12-02T23:00:00Z", [_obs(2, 101.0)])
    clock = Clock("2026-12-03T08:00:00Z")
    store = _store(tmp_path / "v.sqlite", clock=clock)
    sync_observations_to_store(provider, "closes", store)
    provider.add("d1", "2026-12-01T23:00:00Z", [_obs(1, 100.0)])
    clock.now = _utc("2026-12-03T09:00:00Z")
    with pytest.raises(ObservationSyncError) as err:
        sync_observations_to_store(provider, "closes", store)
    assert err.value.code == "late_snapshot_out_of_order"


def test_live_sync_skips_a_snapshot_already_superseded(tmp_path):
    provider = MemoryProvider()
    provider.add("a", "2026-12-01T23:00:00Z", [_obs(1, 100.0)])
    provider.add(
        "b", "2026-12-02T01:00:00Z", [_obs(1, 100.5, rev="r2")], supersedes=("a",)
    )
    store = _store(tmp_path / "v.sqlite", clock=Clock("2026-12-03T08:00:00Z"))
    report = sync_observations_to_store(provider, "closes", store)
    assert report.snapshots_skipped_superseded == ["a"]
    assert report.snapshots_synced == ["b"]


def test_live_superseding_snapshot_cannot_silently_retract(tmp_path):
    provider = MemoryProvider()
    provider.add(
        "a", "2026-12-01T23:00:00Z", [_obs(1, 100.0), _obs(1, 5.0, series="px.vol")]
    )
    clock = Clock("2026-12-02T00:00:00Z")
    store = _store(tmp_path / "v.sqlite", clock=clock)
    sync_observations_to_store(provider, "closes", store)
    provider.add(
        "b", "2026-12-02T01:00:00Z", [_obs(1, 100.5, rev="r2")], supersedes=("a",)
    )
    clock.now = _utc("2026-12-02T02:00:00Z")
    with pytest.raises(ObservationSyncError) as err:
        sync_observations_to_store(provider, "closes", store)
    assert err.value.code == "retraction_unsupported"


def test_partial_snapshots_are_flagged_or_refused(tmp_path):
    provider = MemoryProvider()
    provider.add("p", "2026-12-01T23:00:00Z", [_obs(1, 100.0)], status="partial")
    store = _store(tmp_path / "a.sqlite", clock=Clock("2026-12-03T08:00:00Z"))
    report = sync_observations_to_store(provider, "closes", store)
    assert report.partial_snapshots == ["p"]
    strict = _store(tmp_path / "b.sqlite", clock=Clock("2026-12-03T08:00:00Z"))
    with pytest.raises(ObservationSyncError) as err:
        sync_observations_to_store(provider, "closes", strict, require_complete=True)
    assert err.value.code == "partial_snapshot_refused"
    assert strict.conn.execute("SELECT COUNT(*) FROM vintage_values").fetchone()[0] == 0


def test_empty_snapshot_gets_a_receipt_and_no_rows(tmp_path):
    provider = MemoryProvider()
    provider.add("e", "2026-12-01T23:00:00Z", [])
    store = _store(tmp_path / "v.sqlite", clock=Clock("2026-12-03T08:00:00Z"))
    report = sync_observations_to_store(provider, "closes", store)
    assert report.snapshots_synced == ["e"]
    receipt = sync_receipts(store, "synthetic-prices", "closes")[0]
    assert receipt["batch_sha256"] is None and receipt["status"] == "empty"


# -- tampering -----------------------------------------------------------------


def test_changed_content_under_a_synced_snapshot_id_is_refused(tmp_path):
    provider = _two_days()
    clock = Clock("2026-12-03T08:00:00Z")
    store = _store(tmp_path / "v.sqlite", clock=clock)
    sync_observations_to_store(provider, "closes", store)
    provider.add("d1", "2026-12-01T23:00:00Z", [_obs(1, 777.0, rev="r9")])
    clock.now = _utc("2026-12-03T09:00:00Z")
    with pytest.raises(ObservationSyncError) as err:
        sync_observations_to_store(provider, "closes", store)
    assert err.value.code == "snapshot_tampered"


def test_listing_that_disagrees_with_the_read_snapshot_is_refused(tmp_path):
    provider = _two_days()
    real = provider.snaps["d2"].manifest
    provider.swap["d2"] = real.model_copy(update={"source_revision": "forged"})
    store = _store(tmp_path / "v.sqlite", clock=Clock("2026-12-03T08:00:00Z"))
    with pytest.raises(ObservationSyncError) as err:
        sync_observations_to_store(provider, "closes", store)
    assert err.value.code == "snapshot_tampered"


def test_edited_sync_receipt_is_detected(tmp_path):
    provider = _two_days()
    store = _store(tmp_path / "v.sqlite", clock=Clock("2026-12-03T08:00:00Z"))
    sync_observations_to_store(provider, "closes", store)
    with pytest.raises(Exception, match="append only"):
        store.conn.execute("DELETE FROM provider_observation_syncs")
    store.conn.rollback()
    store.conn.execute("DROP TRIGGER provider_observation_syncs_no_update")
    store.conn.execute(
        "UPDATE provider_observation_syncs SET payload=replace(payload, 'synthetic-test-only', "
        "'cc-by-4.0') WHERE snapshot_id='d1'"
    )
    store.conn.commit()
    with pytest.raises(ObservationSyncError) as err:
        sync_receipts(store, "synthetic-prices", "closes")
    assert err.value.code == "receipt_tampered"


# -- replay stores -------------------------------------------------------------


def test_replay_store_sees_only_snapshots_known_by_the_cutoff(tmp_path):
    provider = _two_days()
    provider.add("d1-fix", "2026-12-04T23:00:00Z", [_obs(1, 99.5, rev="r2")])
    store, report = _replay(
        provider, "closes", tmp_path / "replay.sqlite", "2026-12-03T00:00:00Z"
    )
    assert report.snapshots_synced == ["d1", "d2"]
    assert report.knowledge_clock == REPLAY_CLOCK
    # Recorded at each snapshot's generation time, so intermediate cutoffs work.
    assert _values(store, "2026-12-01T22:59:59Z") == {}
    assert _values(store, "2026-12-01T23:00:00Z") == {("px.close", "2026-12-01"): 100.0}
    assert _values(store, "2026-12-03T00:00:00Z")[("px.close", "2026-12-01")] == 100.0
    assert len(_values(store, "2026-12-03T00:00:00Z")) == 2


def test_replay_applies_superseded_snapshots_before_their_replacement(tmp_path):
    provider = MemoryProvider()
    provider.add("a", "2026-12-01T23:00:00Z", [_obs(1, 100.0)])
    provider.add(
        "b", "2026-12-02T01:00:00Z", [_obs(1, 100.5, rev="r2")], supersedes=("a",)
    )
    store, _ = _replay(
        provider, "closes", tmp_path / "replay.sqlite", "2026-12-03T00:00:00Z"
    )
    assert _values(store, "2026-12-02T00:00:00Z") == {("px.close", "2026-12-01"): 100.0}
    assert _values(store, "2026-12-02T01:00:00Z") == {("px.close", "2026-12-01"): 100.5}


def test_replay_refuses_a_superseding_snapshot_that_drops_values(tmp_path):
    provider = MemoryProvider()
    provider.add(
        "a", "2026-12-01T23:00:00Z", [_obs(1, 100.0), _obs(1, 5.0, series="px.vol")]
    )
    provider.add(
        "b", "2026-12-02T01:00:00Z", [_obs(1, 100.5, rev="r2")], supersedes=("a",)
    )
    with pytest.raises(ObservationSyncError) as err:
        build_observation_replay_store(
            provider, "closes", tmp_path / "replay.sqlite", "2026-12-03T00:00:00Z"
        )
    assert err.value.code == "retraction_unsupported"


def test_replay_store_must_start_empty(tmp_path):
    provider = _two_days()
    path = tmp_path / "replay.sqlite"
    _replay(provider, "closes", path, "2026-12-03T00:00:00Z")
    with pytest.raises(ObservationSyncError) as err:
        build_observation_replay_store(provider, "closes", path, "2026-12-03T00:00:00Z")
    assert err.value.code == "replay_store_not_empty"


@pytest.mark.parametrize(
    ("cutoff", "expected"),
    [
        ("2026-12-01T17:59:59-05:00", []),  # 22:59:59Z, one second early
        ("2026-12-01T18:00:00-05:00", ["d1"]),  # exactly 23:00Z
        ("2026-12-02T08:00:00+09:00", ["d1"]),  # 23:00Z on 12-01 in Tokyo
    ],
)
def test_replay_cutoff_respects_timezone_offsets(tmp_path, cutoff, expected):
    provider = _two_days()
    _, report = _replay(provider, "closes", tmp_path / "r.sqlite", cutoff)
    assert report.snapshots_synced == expected


def test_replays_are_deterministic(tmp_path):
    provider = _two_days()
    provider.add("d1-fix", "2026-12-04T23:00:00Z", [_obs(1, 99.5, rev="r2")])
    snaps = []
    for name in ("one", "two"):
        store, _ = _replay(
            provider, "closes", tmp_path / f"{name}.sqlite", "2026-12-05T00:00:00Z"
        )
        snaps.append(store.asof("2026-12-05T00:00:00Z")["snapshot_sha256"])
    assert snaps[0] == snaps[1]


# -- CLI -----------------------------------------------------------------------


def test_cli_builds_a_replay_store(tmp_path, monkeypatch, capsys):
    provider = _two_days()

    class Registry:
        def get(self, provider_id):
            assert provider_id == "synthetic-prices"
            return provider

    monkeypatch.setattr("data_loader.providers.cli._registry", lambda args: Registry())
    db = tmp_path / "replay.sqlite"
    code = cli_main(
        [
            "sync-observations",
            "synthetic-prices",
            "closes",
            "--db",
            str(db),
            "--asof",
            "2026-12-02T00:00:00Z",
        ]
    )
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "replay" and out["snapshots_synced"] == ["d1"]
    assert (
        cli_main(
            [
                "sync-observations",
                "synthetic-prices",
                "closes",
                "--db",
                str(db),
                "--asof",
                "2026-12-02T00:00:00Z",
            ]
        )
        == 2
    )
