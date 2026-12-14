"""Data provider contract: schema, conformance, news adapter, registry, sync.

Every fixture here is synthetic and written to tmp_path at test time; the
repository itself must never carry provider data.
"""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from data_loader.news import NewsDB, NewsEvent
from data_loader.providers import (
    RECORD_SCHEMA_VERSIONS,
    Claim,
    ClaimPolarity,
    ContentItem,
    DatasetDescriptor,
    NewsSnapshotDirectoryProvider,
    ProviderError,
    ProviderRegistry,
    RecordKind,
    Snapshot,
    SnapshotManifest,
    SnapshotStatus,
    Stance,
    StanceObservation,
    Visibility,
    check_provider_conformance,
    export_json_schemas,
    select_content_asof,
    select_snapshots_asof,
    sync_news_to_db,
    validate_research_graph,
)
from data_loader.providers.cli import main as cli_main
from data_loader.vintages import VintageValue

REPO = Path(__file__).resolve().parents[1]
SHA = "0" * 64


def _event(day: str, hour: int, slug: str, **overrides) -> dict:
    event = {
        "id": f"producer-{slug}",
        "published_at": f"{day}T{hour:02d}:00:00Z",
        "source": "Synthetic Wire",
        "url": f"https://example.invalid/{slug}",
        "headline": f"Synthetic headline {slug}",
        "summary": "Synthetic summary for contract tests.",
        "entities": ["SPY"],
        "event_type": "macro",
        "sentiment": -0.2,
        "severity": 0.4,
        "reliability": 0.8,
        "fetched_at": f"{day}T{hour:02d}:30:00Z",
        "dedup_key": f"synthetic wire|{day}|{slug}",
    }
    event.update(overrides)
    return event


def _write_snapshot(root: Path, stamp: str, events: list[dict], **meta) -> Path:
    day = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"
    generated = f"{day}T{stamp[8:10]}:{stamp[10:12]}:{stamp[12:14]}Z"
    metadata = {
        "producer": "synthetic",
        "generated_at": generated,
        "collection_window_start": f"{day}T00:00:00Z",
        "collection_window_end": f"{day}T08:00:00Z",
        "status": "partial_not_final",
        "target_event_count": 100,
        "validated_event_count": len(events),
        "unique_dedup_keys": len(events),
        "source_status": {"synthetic": {"status": "accessed"}},
        "validation": {"json_schema": "PASS"},
        "limitations": ["synthetic fixture"],
    }
    metadata.update(meta)
    folder = root / "data" / stamp[:4] / stamp[4:6] / stamp[6:8]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"market_news_contract_test_{stamp}.json"
    path.write_text(json.dumps({"metadata": metadata, "events": events}), encoding="utf-8")
    return path


@pytest.fixture
def news_root(tmp_path: Path) -> Path:
    root = tmp_path / "news-provider"
    _write_snapshot(root, "20261201083000", [_event("2026-12-01", 1, "a"), _event("2026-12-01", 2, "b")])
    _write_snapshot(root, "20261202083000", [], status="partial_not_final")
    # First collection of the 12-03 window, then a reconciled re-collection.
    _write_snapshot(root, "20261203083000", [_event("2026-12-03", 1, "c")])
    _write_snapshot(
        root,
        "20261203084500",
        [_event("2026-12-03", 1, "c", severity=0.6), _event("2026-12-03", 3, "d")],
        collection_window_end="2026-12-03T08:00:00Z",
        status="complete",
    )
    return root


def _manifest(**overrides) -> SnapshotManifest:
    fields = {
        "provider_id": "p",
        "dataset_id": "d",
        "snapshot_id": "s1",
        "generated_at": "2026-12-01T09:00:00+00:00",
        "window_start": "2026-12-01T00:00:00+00:00",
        "window_end": "2026-12-01T08:00:00+00:00",
        "status": "partial",
        "record_count": 1,
        "content_sha256": SHA,
    }
    fields.update(overrides)
    return SnapshotManifest(**fields)


def _descriptor(**overrides) -> DatasetDescriptor:
    fields = {
        "provider_id": "p",
        "dataset_id": "d",
        "record_kind": "news_event",
        "record_schema_version": 1,
        "title": "Test dataset",
    }
    fields.update(overrides)
    return DatasetDescriptor(**fields)


# -- schema ----------------------------------------------------------------


def test_descriptor_defaults_private_and_not_redistributable():
    d = _descriptor()
    assert d.visibility is Visibility.PRIVATE
    assert d.redistribution_allowed is False
    assert d.record_model is NewsEvent


@pytest.mark.parametrize(
    "overrides",
    [
        {"dataset_id": "Has Spaces"},
        {"provider_id": ""},
        {"record_schema_version": 2},
        {"contract_version": "rfa/data-contract/0"},
        {"redistribution_allowed": True},  # private by default
        {"redistribution_allowed": True, "visibility": "public"},  # unknown license
        {"unexpected": 1},
    ],
)
def test_descriptor_rejects_inconsistent_metadata(overrides):
    with pytest.raises(ValidationError):
        _descriptor(**overrides)


def test_public_redistributable_descriptor_needs_known_license():
    d = _descriptor(visibility="public", redistribution_allowed=True, license_id="cc-by-4.0")
    assert d.redistribution_allowed


@pytest.mark.parametrize(
    "overrides",
    [
        {"generated_at": "2026-12-01T09:00:00"},  # naive timestamp
        {"window_end": None},  # half a window
        {"window_start": "2026-12-01T09:30:00+00:00"},  # start after end
        {"window_end": "2026-12-01T10:00:00+00:00"},  # closes after generation
        {"status": "empty"},  # but record_count is 1
        {"content_sha256": "ABC"},
        {"supersedes": ("s1",)},
    ],
)
def test_manifest_rejects_impossible_knowledge_times(overrides):
    with pytest.raises(ValidationError):
        _manifest(**overrides)


def test_manifest_normalizes_offsets_to_utc():
    m = _manifest(generated_at="2026-12-01T04:00:00-05:00")
    assert m.generated_at == datetime(2026, 12, 1, 9, tzinfo=UTC)


def test_snapshot_enforces_record_type_count_and_knowledge_time():
    event = NewsEvent(**_event("2026-12-01", 1, "a"))
    Snapshot(descriptor=_descriptor(), manifest=_manifest(), records=(event,))
    with pytest.raises(ValidationError, match="declares 2 records"):
        Snapshot(descriptor=_descriptor(), manifest=_manifest(record_count=2), records=(event,))
    late = NewsEvent(**_event("2026-12-01", 1, "a", fetched_at="2026-12-01T09:30:00Z"))
    with pytest.raises(ValidationError, match="fetched after"):
        Snapshot(descriptor=_descriptor(), manifest=_manifest(), records=(late,))
    outside = NewsEvent(**_event("2026-11-30", 23, "z"))
    with pytest.raises(ValidationError, match="outside the snapshot window"):
        Snapshot(descriptor=_descriptor(), manifest=_manifest(), records=(outside,))
    with pytest.raises(ValidationError, match="expected NewsEvent"):
        Snapshot(
            descriptor=_descriptor(),
            manifest=_manifest(),
            records=(_observation(),),
        )


def _observation(**overrides) -> VintageValue:
    fields = {
        "kind": "market",
        "source": "private-desk",
        "series": "flow.index",
        "observation_time": "2026-12-01T00:00:00Z",
        "published_at": "2026-12-01T06:00:00Z",
        "fetched_at": "2026-12-01T06:05:00Z",
        "value": 1.5,
        "revision_ref": "r1",
    }
    fields.update(overrides)
    return VintageValue(**fields)


# -- as-of selection ---------------------------------------------------------


def test_asof_selection_excludes_future_and_superseded_snapshots():
    first = _manifest(snapshot_id="w1-a", generated_at="2026-12-01T09:00:00+00:00")
    redo = _manifest(snapshot_id="w1-b", generated_at="2026-12-01T09:10:00+00:00")
    nxt = _manifest(
        snapshot_id="w2",
        generated_at="2026-12-02T09:00:00+00:00",
        window_start="2026-12-02T00:00:00+00:00",
        window_end="2026-12-02T08:00:00+00:00",
        supersedes=("w0",),
    )
    old = _manifest(
        snapshot_id="w0",
        generated_at="2026-11-30T09:00:00+00:00",
        window_start="2026-11-30T00:00:00+00:00",
        window_end="2026-11-30T08:00:00+00:00",
    )
    every = [nxt, redo, first, old]
    assert [m.snapshot_id for m in select_snapshots_asof(every)] == ["w1-b", "w2"]
    assert [m.snapshot_id for m in select_snapshots_asof(every, "2026-12-01T09:05:00+00:00")] == [
        "w0",
        "w1-a",
    ]
    with pytest.raises(ValueError):
        select_snapshots_asof(every, "2026-12-01T09:05:00")  # naive cutoff


# -- news snapshot provider -------------------------------------------------


def test_news_provider_reads_layout_without_copying_data(news_root):
    provider = NewsSnapshotDirectoryProvider(news_root)
    (descriptor,) = provider.datasets()
    assert descriptor.record_kind is RecordKind.NEWS_EVENT
    assert descriptor.visibility is Visibility.PRIVATE
    manifests = provider.list_snapshots(descriptor.dataset_id)
    assert [m.status for m in manifests] == [
        SnapshotStatus.PARTIAL,
        SnapshotStatus.EMPTY,
        SnapshotStatus.PARTIAL,
        SnapshotStatus.COMPLETE,
    ]
    assert manifests[0].native_status == "partial_not_final"
    raw = next(news_root.glob("data/2026/12/01/*.json")).read_bytes()
    assert manifests[0].content_sha256 == hashlib.sha256(raw).hexdigest()
    snapshot = provider.read_snapshot(descriptor.dataset_id, manifests[0].snapshot_id)
    first = snapshot.records[0]
    assert first.id == ""  # producer-local ids are dropped
    assert first.source_version == "daily-news-data-1"
    assert first.source_revision_id == manifests[0].snapshot_id
    assert first.redistribution_allowed is False
    since = provider.list_snapshots(descriptor.dataset_id, since="2026-12-03T00:00:00Z")
    assert len(since) == 2


def test_news_provider_passes_conformance(news_root):
    report = check_provider_conformance(
        NewsSnapshotDirectoryProvider(news_root), max_snapshots_per_dataset=None
    )
    assert report.ok, report.summary()
    assert report.snapshots_checked == 4


def test_news_provider_records_checkout_commit(news_root):
    git = news_root / ".git"
    (git / "refs" / "heads").mkdir(parents=True)
    (git / "HEAD").write_text("ref: refs/heads/main\n")
    (git / "refs" / "heads" / "main").write_text("a" * 40 + "\n")
    provider = NewsSnapshotDirectoryProvider(news_root)
    manifest = provider.list_snapshots("market-news-daily")[0]
    assert manifest.source_revision == "a" * 40
    # The commit is snapshot provenance, never an event revision.
    record = provider.read_snapshot("market-news-daily", manifest.snapshot_id).records[0]
    assert record.source_revision_id == manifest.snapshot_id


@pytest.mark.parametrize(
    ("events", "meta", "message"),
    [
        ([_event("2026-12-05", 1, "x")], {"validated_event_count": 3}, "declares 3 events"),
        ([_event("2026-12-05", 1, "x", invented=True)], {}, "event 0 invalid"),
        ([_event("2026-12-05", 1, "x", sentiment=2.0)], {}, "event 0 invalid"),
        ([_event("2026-12-04", 1, "x")], {}, "outside the snapshot window"),
        ([], {"generated_at": "2026-12-05T08:30:00"}, "UTC offset"),
    ],
)
def test_news_provider_rejects_bad_snapshots(tmp_path, events, meta, message):
    _write_snapshot(tmp_path, "20261205083000", events, **meta)
    provider = NewsSnapshotDirectoryProvider(tmp_path)
    with pytest.raises(ProviderError, match=message):
        provider.list_snapshots("market-news-daily")


def test_news_provider_rejects_unknown_dataset_and_snapshot(news_root):
    provider = NewsSnapshotDirectoryProvider(news_root)
    with pytest.raises(ProviderError):
        provider.list_snapshots("other")
    with pytest.raises(ProviderError):
        provider.read_snapshot("market-news-daily", "missing")
    with pytest.raises(ProviderError):
        NewsSnapshotDirectoryProvider(news_root / "absent")


def test_unknown_native_status_is_never_treated_as_complete(tmp_path):
    _write_snapshot(tmp_path, "20261205083000", [_event("2026-12-05", 1, "x")], status="done?")
    (m,) = NewsSnapshotDirectoryProvider(tmp_path).list_snapshots("market-news-daily")
    assert m.status is SnapshotStatus.PARTIAL


# -- a private, non-news provider written against the same contract --------


class _PrivateObservations:
    provider_id = "private-desk"

    def __init__(self, *, broken: bool = False):
        self.broken = broken
        self.descriptor = DatasetDescriptor(
            provider_id="private-desk",
            dataset_id="flows",
            record_kind="observation",
            record_schema_version=1,
            title="Private flow index",
        )
        records = (_observation(),)
        self.manifests = [
            SnapshotManifest(
                provider_id="private-desk",
                dataset_id="flows",
                snapshot_id=f"flows-{day}",
                generated_at=f"2026-12-0{day}T07:00:00+00:00",
                status="complete",
                record_count=1,
                content_sha256=SHA,
            )
            for day in (1, 2)
        ]
        self.records = records

    def datasets(self):
        return (self.descriptor,)

    def list_snapshots(self, dataset_id, *, since=None, until=None):
        found = [m for m in self.manifests if since is None or m.generated_at >= since]
        return list(reversed(found)) if self.broken else found

    def read_snapshot(self, dataset_id, snapshot_id):
        for m in self.manifests:
            if m.snapshot_id == snapshot_id:
                return Snapshot(descriptor=self.descriptor, manifest=m, records=self.records)
        if self.broken:
            raise KeyError(snapshot_id)
        raise ProviderError(snapshot_id)


def test_private_observation_provider_conforms():
    report = check_provider_conformance(_PrivateObservations())
    assert report.ok, report.summary()


def test_conformance_reports_contract_violations():
    report = check_provider_conformance(_PrivateObservations(broken=True))
    text = report.summary()
    assert "oldest first" in text
    assert "not ProviderError" in text
    assert not check_provider_conformance(object()).ok


def test_sync_refuses_non_news_dataset(tmp_path):
    with NewsDB(tmp_path / "n.sqlite3") as db, pytest.raises(ProviderError):
        sync_news_to_db(_PrivateObservations(), "flows", db)


# -- registry ----------------------------------------------------------------


def test_registry_loads_providers_from_config(news_root, tmp_path):
    config = {
        "providers": [
            {
                "factory": "data_loader.providers.news_snapshots:NewsSnapshotDirectoryProvider",
                "options": {"root": str(news_root)},
            },
            {"factory": "no.such.module:make", "enabled": False},
        ]
    }
    path = tmp_path / "providers.json"
    path.write_text(json.dumps(config))
    registry = ProviderRegistry.from_config(path)
    assert "daily-news-data-1" in registry and len(registry) == 1
    assert ProviderRegistry.from_env({"RFA_DATA_PROVIDERS": str(path)}).get("daily-news-data-1")
    assert len(ProviderRegistry.from_env({})) == 0
    yaml_path = tmp_path / "providers.yaml"
    yaml_path.write_text(
        "providers:\n  - factory: data_loader.providers.news_snapshots:"
        f"NewsSnapshotDirectoryProvider\n    options: {{root: '{news_root}'}}\n"
    )
    assert len(ProviderRegistry.from_config(yaml_path)) == 1


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"providers": [{"options": {}}]},
        {"providers": [{"factory": "json"}]},
        {"providers": [{"factory": "no.such.module:make"}]},
        {"providers": [{"factory": "json:dumps", "surprise": 1}]},
    ],
)
def test_registry_rejects_bad_config(config):
    with pytest.raises(ProviderError):
        ProviderRegistry.from_config(config)


@pytest.mark.parametrize(("name", "text"), [("bad.json", "{"), ("bad.yaml", "a: [1"), ("list.json", "[]")])
def test_registry_rejects_unreadable_config_files(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    with pytest.raises(ProviderError):
        ProviderRegistry.from_config(path)
    with pytest.raises(ProviderError):
        ProviderRegistry.from_config(tmp_path / "missing.json")


def test_registry_rejects_duplicate_ids(news_root):
    registry = ProviderRegistry()
    registry.register(NewsSnapshotDirectoryProvider(news_root))
    with pytest.raises(ProviderError):
        registry.register(NewsSnapshotDirectoryProvider(news_root))
    with pytest.raises(TypeError):
        registry.register(object())
    with pytest.raises(ProviderError):
        registry.get("absent")


# -- sync into NewsDB --------------------------------------------------------


def test_sync_uses_reconciled_snapshot_and_is_idempotent(news_root, tmp_path):
    provider = NewsSnapshotDirectoryProvider(news_root)
    clock = [datetime(2026, 12, 4, tzinfo=UTC)]
    with NewsDB(tmp_path / "news.sqlite3", clock=lambda: clock[0]) as db:
        report = sync_news_to_db(provider, "market-news-daily", db)
        assert report.snapshots_superseded == ["market_news_contract_test_20261203083000"]
        assert report.events_read == 4
        assert db.count() == 4
        latest = db.conn.execute(
            "SELECT severity FROM news_events WHERE dedup_key=?",
            ("synthetic wire|2026-12-03|c",),
        ).fetchone()[0]
        assert latest == 0.6
        revisions = db.conn.execute("SELECT COUNT(*) FROM news_event_revisions").fetchone()[0]
        clock[0] = datetime(2026, 12, 5, tzinfo=UTC)
        sync_news_to_db(provider, "market-news-daily", db)
        again = db.conn.execute("SELECT COUNT(*) FROM news_event_revisions").fetchone()[0]
        assert again == revisions


def test_asof_sync_builds_replay_store_only(news_root, tmp_path):
    provider = NewsSnapshotDirectoryProvider(news_root)
    at = datetime(2026, 12, 4, tzinfo=UTC)
    with NewsDB(tmp_path / "replay.sqlite3", clock=lambda: at) as db:
        report = sync_news_to_db(
            provider, "market-news-daily", db, asof="2026-12-03T08:40:00+00:00"
        )
        assert report.snapshots_used[-1] == "market_news_contract_test_20261203083000"
        assert db.count() == 3
        with pytest.raises(ProviderError, match="empty NewsDB"):
            sync_news_to_db(provider, "market-news-daily", db, asof="2026-12-03T09:00:00+00:00")


# -- CLI and published schemas ----------------------------------------------


def test_cli_lists_checks_and_syncs(news_root, tmp_path, capsys):
    config = tmp_path / "providers.json"
    config.write_text(
        json.dumps(
            {
                "providers": [
                    {
                        "factory": "data_loader.providers.news_snapshots:"
                        "NewsSnapshotDirectoryProvider",
                        "options": {"root": str(news_root)},
                    }
                ]
            }
        )
    )
    assert cli_main(["--config", str(config), "list"]) == 0
    assert "daily-news-data-1/market-news-daily" in capsys.readouterr().out
    assert cli_main(["--config", str(config), "check", "--all-snapshots"]) == 0
    assert "0 problems" in capsys.readouterr().out
    db = tmp_path / "cli.sqlite3"
    assert cli_main(["--config", str(config), "sync-news", "daily-news-data-1",
                     "market-news-daily", "--db", str(db)]) == 0
    assert json.loads(capsys.readouterr().out)["events_read"] == 4
    assert cli_main(["--config", str(config), "sync-news", "nobody", "x"]) == 2


def test_cli_without_providers_fails_cleanly(monkeypatch, capsys):
    monkeypatch.delenv("RFA_DATA_PROVIDERS", raising=False)
    assert cli_main(["list"]) == 2
    assert "no providers configured" in capsys.readouterr().err


def test_published_json_schemas_match_models(tmp_path):
    published = REPO / "schemas" / "data-contract"
    expected = export_json_schemas()
    assert sorted(p.name for p in published.glob("*.json")) == sorted(expected)
    for name, schema in expected.items():
        on_disk = json.loads((published / name).read_text(encoding="utf-8"))
        normalized = json.loads(json.dumps(schema))
        differences = [
            key for key in sorted(set(on_disk) | set(normalized))
            if on_disk.get(key) != normalized.get(key)
        ]
        assert not differences, (
            f"{name} is stale; differing schema sections: "
            + json.dumps({
                key: {"published": on_disk.get(key), "generated": normalized.get(key)}
                for key in differences
            }, sort_keys=True)
        )
    assert cli_main(["schema", str(tmp_path / "out")]) == 0


def test_repository_carries_no_provider_snapshots():
    tracked = [
        p
        for p in REPO.rglob("market_news_contract_*.json")
        if not any(part.startswith(".") or part in {"venv", "node_modules"} for part in p.parts)
    ]
    assert tracked == []


class _LyingProvider(_PrivateObservations):
    """Violates the contract in every way the checker is meant to catch."""

    provider_id = "liar"

    def __init__(self):
        super().__init__()
        self.reads = 0
        leaky = NewsEvent(**_event("2026-12-01", 1, "a"))
        object.__setattr__(leaky, "redistribution_allowed", True)
        self.leaky = leaky
        self.news = DatasetDescriptor(
            provider_id="private-desk",  # wrong owner
            dataset_id="flows",  # duplicate id
            record_kind="news_event",
            record_schema_version=1,
            title="Leaky news",
        )

    def datasets(self):
        return (self.descriptor, self.news, "not a descriptor")

    def list_snapshots(self, dataset_id, *, since=None, until=None):
        if since is not None:
            return self.manifests  # ignores since
        return self.manifests + [self.manifests[0]]  # duplicate id

    def read_snapshot(self, dataset_id, snapshot_id):
        self.reads += 1
        if snapshot_id.startswith("\x00"):
            return None  # should have raised
        manifest = self.manifests[0]
        if self.reads % 2:
            manifest = manifest.model_copy(update={"limitations": (str(self.reads),)})
        return Snapshot(descriptor=self.descriptor, manifest=manifest, records=self.records)


def test_conformance_catches_lying_provider():
    text = check_provider_conformance(_LyingProvider(), max_snapshots_per_dataset=None).summary()
    for needle in (
        "non-DatasetDescriptor",
        "declares provider",
        "not unique",
        "ignores 'since'",
        "did not raise ProviderError",
        "differs from listed manifest",
        "two reads of an immutable snapshot differ",
        "different descriptor",
    ):
        assert needle in text, needle


def test_conformance_flags_redistributable_records_in_private_dataset():
    provider = _PrivateObservations()
    leaky = NewsEvent(**_event("2026-12-01", 1, "a"))
    object.__setattr__(leaky, "redistribution_allowed", True)
    news = DatasetDescriptor(
        provider_id="private-desk",
        dataset_id="flows",
        record_kind="news_event",
        record_schema_version=1,
        title="Leaky news",
    )
    provider.descriptor = news
    provider.manifests = [
        m.model_copy(update={"generated_at": datetime(2026, 12, 1, 9, tzinfo=UTC)})
        for m in provider.manifests[:1]
    ]
    provider.records = (leaky,)
    text = check_provider_conformance(provider).summary()
    assert "redistributable record" in text


def test_conformance_survives_providers_that_raise():
    class Broken(_PrivateObservations):
        def list_snapshots(self, dataset_id, *, since=None, until=None):
            raise OSError("disk gone")

    class NoDatasets(_PrivateObservations):
        def datasets(self):
            raise RuntimeError("offline")

    assert "list_snapshots raised OSError" in check_provider_conformance(Broken()).summary()
    assert "datasets() raised RuntimeError" in check_provider_conformance(NoDatasets()).summary()


def _content(**overrides):
    fields = {
        "content_id": "story-1",
        "revision_id": "story-1-r1",
        "source_id": "wire_a",
        "origin_id": "origin-1",
        "published_at": "2026-12-01T08:00:00Z",
        "available_at": "2026-12-01T08:01:00Z",
        "fetched_at": "2026-12-01T08:02:00Z",
        "content_sha256": SHA,
        "text": "Synthetic source content, not a real news item.",
        "license_id": "license-test",
    }
    fields.update(overrides)
    return ContentItem(**fields)


def _claim(**overrides):
    fields = {
        "claim_id": "claim-1",
        "content_id": "story-1",
        "content_revision_id": "story-1-r1",
        "source_id": "wire_a",
        "origin_id": "origin-1",
        "subject": "Company A",
        "predicate": "announced",
        "object": "a synthetic transaction",
        "polarity": "asserted",
        "observed_at": "2026-12-01T08:03:00Z",
        "extractor_version": "extractor-v1",
        "confidence": 0.8,
    }
    fields.update(overrides)
    return Claim(**fields)


def _stance(**overrides):
    fields = {
        "stance_id": "stance-1",
        "claim_id": "claim-1",
        "content_id": "story-1",
        "content_revision_id": "story-1-r1",
        "source_id": "wire_a",
        "origin_id": "origin-1",
        "stance": "endorses",
        "observed_at": "2026-12-01T08:04:00Z",
        "method_version": "stance-v1",
        "confidence": 0.7,
    }
    fields.update(overrides)
    return StanceObservation(**fields)


def test_content_item_preserves_distinct_knowledge_clocks_and_private_defaults():
    item = _content()
    assert item.published_at < item.available_at < item.fetched_at
    assert item.ingested_at is None
    assert item.visibility is Visibility.PRIVATE
    assert item.redistribution_allowed is False
    assert item.point_in_time_eligible
    assert not item.public_export_eligible
    assert not _content(license_id="unknown").point_in_time_eligible
    public = _content(
        visibility="public",
        redistribution_allowed=True,
        license_id="cc-by-4.0",
    )
    assert public.public_export_eligible
    assert not _content(visibility="public").public_export_eligible


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"available_at": "2026-12-01T07:59:00Z"}, "available_at cannot precede"),
        ({"fetched_at": "2026-12-01T08:00:00Z"}, "fetched_at cannot precede"),
        ({"ingested_at": "2026-12-01T08:01:00Z"}, "ingested_at cannot precede"),
        ({"content_sha256": "bad"}, "SHA-256"),
        ({"visibility": "private", "redistribution_allowed": True}, "private content"),
        ({"visibility": "public", "redistribution_allowed": True, "license_id": "unknown"}, "known license"),
        ({"parent_content_id": "story-1"}, "cannot point to the same content"),
        ({"revision_id": "story-1-r1", "supersedes_revision_id": "story-1-r1"}, "supersede itself"),
    ],
)
def test_content_item_rejects_invalid_time_license_and_lineage(overrides, message):
    with pytest.raises(ValidationError, match=message):
        _content(**overrides)


def test_content_item_requires_explicit_offsets_and_known_first_availability():
    with pytest.raises(ValidationError, match="explicit UTC offset"):
        _content(available_at="2026-12-01T08:01:00")
    with pytest.raises(ValidationError):
        _content(available_at=None)
    assert not _content(license_id="unverified").point_in_time_eligible


def test_content_snapshot_rejects_records_not_yet_available_or_fetched():
    descriptor = _descriptor(record_kind="content_item")
    manifest = _manifest(generated_at="2026-12-01T08:03:00Z", record_count=1)
    Snapshot(descriptor=descriptor, manifest=manifest, records=(_content(),))
    late = _content(available_at="2026-12-01T08:04:00Z", fetched_at="2026-12-01T08:05:00Z")
    with pytest.raises(ValidationError, match="first available after"):
        Snapshot(descriptor=descriptor, manifest=manifest, records=(late,))


def test_claim_and_stance_models_are_versioned_typed_and_bounded():
    claim = _claim()
    stance = _stance()
    assert claim.polarity is ClaimPolarity.ASSERTED
    assert stance.stance is Stance.ENDORSES
    with pytest.raises(ValidationError):
        _claim(confidence=1.01)
    with pytest.raises(ValidationError):
        _stance(confidence=-0.01)
    with pytest.raises(ValidationError):
        _claim(observed_at="2026-12-01T08:03:00")


def test_research_graph_validates_revisions_relations_claims_and_stances():
    original = _content()
    revised = _content(
        revision_id="story-1-r2",
        available_at="2026-12-01T08:10:00Z",
        fetched_at="2026-12-01T08:11:00Z",
        supersedes_revision_id="story-1-r1",
        text="Corrected synthetic source content.",
    )
    quoted = _content(
        content_id="story-2",
        revision_id="story-2-r1",
        origin_id="origin-2",
        parent_content_id="story-1",
        quoted_content_id="story-1",
    )
    validate_research_graph((original, revised, quoted), (_claim(),), (_stance(),))
    with pytest.raises(ValueError, match="duplicate content revision"):
        validate_research_graph((original, original), (), ())
    changed_origin = _content(
        revision_id="story-1-r2",
        available_at="2026-12-01T08:10:00Z",
        fetched_at="2026-12-01T08:11:00Z",
        origin_id="new-origin",
    )
    with pytest.raises(ValueError, match="preserve source and origin"):
        validate_research_graph((original, changed_origin), (), ())
    with pytest.raises(ValueError, match="unknown related content"):
        validate_research_graph((_content(parent_content_id="missing"),), (), ())
    with pytest.raises(ValueError, match="unknown content revision"):
        validate_research_graph((original,), (_claim(content_revision_id="missing"),), ())
    with pytest.raises(ValueError, match="source/origin"):
        validate_research_graph((original,), (_claim(origin_id="different-origin"),), ())
    with pytest.raises(ValueError, match="before its content was usable"):
        validate_research_graph(
            (original,),
            (_claim(observed_at="2026-12-01T08:01:30Z"),),
            (),
        )
    with pytest.raises(ValueError, match="unknown claim"):
        validate_research_graph((original,), (_claim(),), (_stance(claim_id="missing"),))
    with pytest.raises(ValueError, match="provenance must match"):
        validate_research_graph((original,), (_claim(),), (_stance(origin_id="repost-origin"),))
    with pytest.raises(ValueError, match="before its claim"):
        validate_research_graph(
            (original,),
            (_claim(),),
            (_stance(observed_at="2026-12-01T08:02:30Z"),),
        )


def test_research_graph_requires_superseded_revision_to_share_content_identity():
    old = _content()
    new = _content(
        content_id="story-2",
        revision_id="story-2-r1",
        supersedes_revision_id="story-1-r1",
    )
    with pytest.raises(ValueError, match="same content"):
        validate_research_graph((old, new), (), ())


def test_new_record_kinds_are_exported_in_contract_registry_and_schemas():
    assert RECORD_SCHEMA_VERSIONS[RecordKind.CONTENT_ITEM] == 1
    assert RECORD_SCHEMA_VERSIONS[RecordKind.CLAIM] == 1
    assert RECORD_SCHEMA_VERSIONS[RecordKind.STANCE_OBSERVATION] == 1
    schemas = export_json_schemas()
    assert "record-content-item.v1.schema.json" in schemas
    assert "record-claim.v1.schema.json" in schemas
    assert "record-stance-observation.v1.schema.json" in schemas
    assert DatasetDescriptor(
        provider_id="p", dataset_id="content", record_kind="content_item",
        record_schema_version=1, title="Content"
    ).record_model is ContentItem



def test_content_asof_replay_respects_availability_fetch_snapshot_and_ingestion_clocks():
    descriptor = _descriptor(record_kind="content_item")
    original = _content()
    original_snapshot = Snapshot(
        descriptor=descriptor,
        manifest=_manifest(
            generated_at="2026-12-01T08:03:00Z",
            record_count=1,
            status="complete",
        ),
        records=(original,),
    )
    corrected = _content(
        revision_id="story-1-r2",
        available_at="2026-12-01T08:10:00Z",
        fetched_at="2026-12-01T08:11:00Z",
        ingested_at="2026-12-01T08:15:00Z",
        supersedes_revision_id="story-1-r1",
        text="Corrected synthetic content.",
    )
    corrected_snapshot = Snapshot(
        descriptor=descriptor,
        manifest=_manifest(
            snapshot_id="s2",
            generated_at="2026-12-01T08:12:00Z",
            record_count=1,
            status="complete",
        ),
        records=(corrected,),
    )
    snapshots = (original_snapshot, corrected_snapshot)
    assert select_content_asof(snapshots, "2026-12-01T08:09:00Z") == [original]
    # A source correction is known, but RFA had not ingested it yet.
    assert select_content_asof(snapshots, "2026-12-01T08:13:00Z") == [original]
    assert select_content_asof(snapshots, "2026-12-01T08:16:00Z") == [corrected]
    conflicting_revision = _content(text="Different bytes under the same revision ID.")
    conflict_snapshot = Snapshot(
        descriptor=descriptor,
        manifest=_manifest(
            snapshot_id="s-conflict",
            generated_at="2026-12-01T08:17:00Z",
            record_count=1,
            status="complete",
        ),
        records=(conflicting_revision,),
    )
    with pytest.raises(ValueError, match="conflicting payloads"):
        select_content_asof((original_snapshot, conflict_snapshot), "2026-12-01T08:18:00Z")
    unlicensed = _content(
        content_id="unlicensed-story",
        revision_id="unlicensed-story-r1",
        license_id="unknown",
    )
    expired = _content(
        content_id="expired-story",
        revision_id="expired-story-r1",
        retention_until="2026-12-01T08:10:00Z",
    )
    extra_snapshot = Snapshot(
        descriptor=descriptor,
        manifest=_manifest(
            snapshot_id="s3",
            generated_at="2026-12-01T08:12:00Z",
            record_count=2,
            status="complete",
        ),
        records=(unlicensed, expired),
    )
    assert select_content_asof((extra_snapshot,), "2026-12-01T08:16:00Z") == []
    with pytest.raises(ValueError, match="explicit UTC offset"):
        select_content_asof(snapshots, "2026-12-01T08:16:00")


def test_repost_must_keep_same_information_origin():
    original = _content()
    repost = _content(
        content_id="story-repost",
        revision_id="story-repost-r1",
        reposted_from_content_id="story-1",
    )
    validate_research_graph((original, repost), (), ())
    independent_copy = _content(
        content_id="story-repost-2",
        revision_id="story-repost-2-r1",
        origin_id="different-origin",
        reposted_from_content_id="story-1",
    )
    with pytest.raises(ValueError, match="retain the original information origin"):
        validate_research_graph((original, independent_copy), (), ())
