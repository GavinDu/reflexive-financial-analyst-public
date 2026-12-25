"""Provider for directories of daily news snapshot files.

Reads the layout used by the ``daily-news-data-1`` repository::

    <root>/data/YYYY/MM/DD/<name>_YYYYMMDDHHMMSS.json

where each file is ``{"metadata": {...}, "events": [NewsEvent-shaped dicts]}``.
The data stays wherever the provider's checkout lives; this module only reads
it, so the public repository never vendors any news. Point it at a local
clone with ``root=...`` (or via a provider config entry, see
:mod:`data_loader.providers.registry`).

Snapshot ids. The id is the file name without ``.json``. A file kept under
another day than the one in its name (a late collection of that day) gets the
day added, ``<name>@YYYY-MM-DD``, because one late run writes the same name
under many days. The id depends on the file's own path only, so it does not
change when other files arrive.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from data_loader.news import NewsEvent

from .contract import ProviderError
from .schema import (
    RECORD_SCHEMA_VERSIONS,
    DatasetDescriptor,
    NewsScorer,
    RecordKind,
    ScoringMethod,
    Snapshot,
    SnapshotManifest,
    SnapshotStatus,
    Visibility,
    _aware_utc,
)

DEFAULT_PROVIDER_ID = "daily-news-data-1"
DEFAULT_DATASET_ID = "market-news-daily"
DEFAULT_PATTERN = "data/*/*/*/*.json"

# Native status strings -> provider-neutral completeness. Anything unknown is
# treated as partial: never assume a snapshot is complete without saying so.
_STATUS_MAP = {
    "complete": SnapshotStatus.COMPLETE,
    "final": SnapshotStatus.COMPLETE,
    "partial": SnapshotStatus.PARTIAL,
    "partial_not_final": SnapshotStatus.PARTIAL,
}

# What scored the stories of each producer in the ``daily-news-data-1`` archive.
# Its files don't say, so it is written down here; a file that does say (metadata
# ``scorer``) wins. Checked on 2026-12-24: the archive's own scripts score the
# four below "gpt" from word lists and article tone (tools/backfill_*.py), and
# the "gpt" files have no script: GPT read, summed up and scored each story.
_RULE = ScoringMethod.RULE
PRODUCER_SCORERS: dict[str, NewsScorer] = {
    "gpt": NewsScorer(method=ScoringMethod.MODEL, name="gpt"),
    "google-news-rss": NewsScorer(method=_RULE, name="headline word list"),
    "gdelt-doc-api": NewsScorer(method=_RULE, name="headline word list"),
    "gdelt-gkg-backfill": NewsScorer(method=_RULE, name="article tone and word list"),
    "gdelt-gkg-backfill-general": NewsScorer(
        method=_RULE, name="article tone and word list"),
}

_STAMP = re.compile(r"_(\d{8})\d{6}[A-Z]?$")


def _snapshot_id(path: Path) -> str:
    """The file name, plus the folder's day when the name was stamped on another."""
    day = "-".join(path.parts[-4:-1])
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
        return path.stem
    stamp = _STAMP.search(path.stem)
    if stamp and stamp.group(1) == day.replace("-", ""):
        return path.stem
    return f"{path.stem}@{day}"


def _git_head(root: Path) -> str | None:
    """The checkout's commit, read from .git without running git."""
    git = root / ".git"
    try:
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref: "):
            return head or None
        ref = head[5:]
        ref_file = git / ref
        if ref_file.is_file():
            return ref_file.read_text(encoding="utf-8").strip() or None
        packed = git / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref:
                    return parts[0]
    except OSError:
        return None
    return None


class NewsSnapshotDirectoryProvider:
    """Read-only provider over a directory of immutable news snapshots."""

    def __init__(
        self,
        root: str | Path,
        *,
        provider_id: str = DEFAULT_PROVIDER_ID,
        dataset_id: str = DEFAULT_DATASET_ID,
        title: str = "Daily verified market news snapshots",
        pattern: str = DEFAULT_PATTERN,
        visibility: Visibility | str = Visibility.PRIVATE,
        license_id: str = "unknown",
        source_revision: str | None = None,
        producer_scorers: Mapping[str, NewsScorer | dict[str, Any]] | None = None,
    ):
        """``producer_scorers`` adds to, or corrects, ``PRODUCER_SCORERS``."""
        self.root = Path(root).expanduser()
        if not self.root.is_dir():
            raise ProviderError(f"news snapshot root {self.root} is not a directory")
        self.provider_id = provider_id
        self.pattern = pattern
        self.license_id = license_id
        self.source_revision = source_revision or _git_head(self.root)
        self._scorers = PRODUCER_SCORERS | {
            k: NewsScorer.model_validate(v) for k, v in (producer_scorers or {}).items()
        }
        self._descriptor = DatasetDescriptor(
            provider_id=provider_id,
            dataset_id=dataset_id,
            record_kind=RecordKind.NEWS_EVENT,
            record_schema_version=RECORD_SCHEMA_VERSIONS[RecordKind.NEWS_EVENT],
            title=title,
            description=f"News snapshots read from {pattern} under a provider checkout.",
            visibility=Visibility(visibility),
            license_id=license_id,
            redistribution_allowed=False,
            cadence="daily",
        )
        self._cache: dict[str, tuple[SnapshotManifest, tuple[NewsEvent, ...]]] = {}
        self._path_of: dict[str, Path] = {}  # from the last look at the tree

    # -- DataProvider -----------------------------------------------------

    def datasets(self) -> Sequence[DatasetDescriptor]:
        return (self._descriptor,)

    def list_snapshots(
        self,
        dataset_id: str,
        *,
        since: datetime | str | None = None,
        until: datetime | str | None = None,
    ) -> Sequence[SnapshotManifest]:
        self._require_dataset(dataset_id)
        lo = _aware_utc(since, "since") if since is not None else None
        hi = _aware_utc(until, "until") if until is not None else None
        manifests = [self._load(path)[0] for path in self._paths()]
        manifests = [
            m
            for m in manifests
            if (lo is None or m.generated_at >= lo) and (hi is None or m.generated_at <= hi)
        ]
        manifests.sort(key=lambda m: (m.generated_at, m.snapshot_id))
        return tuple(manifests)

    def read_snapshot(self, dataset_id: str, snapshot_id: str) -> Snapshot:
        self._require_dataset(dataset_id)
        path = self._path_of.get(snapshot_id)
        if path is None or not path.is_file():
            self._paths()
            path = self._path_of.get(snapshot_id)
        if path is None:
            raise ProviderError(f"no snapshot {snapshot_id!r} in {dataset_id!r}")
        manifest, events = self._load(path)
        return Snapshot(descriptor=self._descriptor, manifest=manifest, records=events)

    # -- internals --------------------------------------------------------

    def _require_dataset(self, dataset_id: str) -> None:
        if dataset_id != self._descriptor.dataset_id:
            raise ProviderError(
                f"provider {self.provider_id!r} has no dataset {dataset_id!r}"
            )

    def _paths(self) -> list[Path]:
        paths = sorted(p for p in self.root.glob(self.pattern) if p.is_file())
        ids = [_snapshot_id(p) for p in paths]
        if len(ids) != len(set(ids)):
            twice = next(i for i in ids if ids.count(i) > 1)
            raise ProviderError(f"two files have the snapshot id {twice!r}")
        self._path_of = dict(zip(ids, paths, strict=True))
        return paths

    def _load(self, path: Path) -> tuple[SnapshotManifest, tuple[NewsEvent, ...]]:
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        snapshot_id = _snapshot_id(path)
        cached = self._cache.get(snapshot_id)
        if cached is not None and cached[0].content_sha256 == digest:
            return cached
        where = path.relative_to(self.root).as_posix()
        try:
            document = json.loads(raw.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderError(f"{where}: not valid JSON: {exc}") from exc
        if not isinstance(document, dict) or not isinstance(document.get("metadata"), dict):
            raise ProviderError(f"{where}: expected an object with 'metadata' and 'events'")
        events_raw = document.get("events")
        if not isinstance(events_raw, list):
            raise ProviderError(f"{where}: 'events' must be a list")
        meta: dict[str, Any] = document["metadata"]
        events = tuple(
            self._event(item, i, snapshot_id, where) for i, item in enumerate(events_raw)
        )
        declared = meta.get("validated_event_count")
        if declared is not None and declared != len(events):
            raise ProviderError(
                f"{where}: metadata declares {declared} events, file has {len(events)}"
            )
        backfill = meta.get("backfill", False)
        if not isinstance(backfill, bool):
            raise ProviderError(f"{where}: metadata 'backfill' must be true or false")
        producer = meta.get("producer")
        scorer = meta.get("scorer")
        if scorer is None and isinstance(producer, str):
            scorer = self._scorers.get(producer)
        native = str(meta.get("status", ""))
        status = (
            SnapshotStatus.EMPTY
            if not events
            else _STATUS_MAP.get(native.strip().lower(), SnapshotStatus.PARTIAL)
        )
        try:
            manifest = SnapshotManifest(
                provider_id=self.provider_id,
                dataset_id=self._descriptor.dataset_id,
                snapshot_id=snapshot_id,
                generated_at=meta.get("generated_at"),
                window_start=meta.get("collection_window_start"),
                window_end=meta.get("collection_window_end"),
                status=status,
                native_status=native,
                record_count=len(events),
                content_sha256=digest,
                source_revision=self.source_revision,
                source_status=dict(meta.get("source_status") or {}),
                limitations=tuple(str(x) for x in meta.get("limitations") or ()),
                backfill=backfill,
                producer=producer,
                scorer=scorer,
            )
            # Validate the window/knowledge-time invariants once, here.
            Snapshot(descriptor=self._descriptor, manifest=manifest, records=events)
        except ValidationError as exc:
            raise ProviderError(f"{where}: {exc}") from exc
        self._cache[snapshot_id] = (manifest, events)
        return manifest, events

    def _event(self, item: Any, index: int, snapshot_id: str, where: str) -> NewsEvent:
        if not isinstance(item, dict):
            raise ProviderError(f"{where}: event {index} is not an object")
        payload = dict(item)
        # Producer-local ids restart per file; NewsDB derives a stable id
        # from dedup_key instead.
        payload["id"] = ""
        # Snapshots are immutable, so the snapshot id is the revision. The
        # checkout commit stays on the manifest: using it here would turn
        # every unrelated commit in the data repo into a fake new revision.
        payload.setdefault("source_version", self.provider_id)
        payload.setdefault("source_revision_id", snapshot_id)
        payload.setdefault("license_id", self.license_id)
        try:
            return NewsEvent.model_validate(payload)
        except ValidationError as exc:
            raise ProviderError(f"{where}: event {index} invalid: {exc}") from exc
