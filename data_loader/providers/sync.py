"""Load provider snapshots into the stores the analyst core already reads.

The core keeps reading ``NewsDB`` exactly as before; this module is the one
bridge from any news-event provider into it. Observation datasets are served
through the same contract and can be bridged into ``VintageStore`` the same
way when a consumer needs them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from data_loader.news import NewsDB, NewsEvent

from .contract import DataProvider, ProviderError, descriptor_for, select_snapshots_asof
from .schema import RecordKind
from .stories import earlier_copies


@dataclass
class NewsSyncReport:
    provider_id: str
    dataset_id: str
    snapshots_listed: int = 0
    snapshots_used: list[str] = field(default_factory=list)
    snapshots_superseded: list[str] = field(default_factory=list)
    partial_snapshots: list[str] = field(default_factory=list)
    events_read: int = 0
    # Stories another source had already delivered; not stored a second time.
    events_repeated: int = 0
    events_submitted: int = 0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def sync_news_to_db(
    provider: DataProvider,
    dataset_id: str,
    db: NewsDB,
    *,
    asof: datetime | str | None = None,
    since: datetime | str | None = None,
) -> NewsSyncReport:
    """Upsert every event a decision at ``asof`` could have known.

    With ``asof`` unset this is the routine daily sync into the live store.
    With ``asof`` set it builds a historical replay store and refuses a
    non-empty database.

    Snapshots are applied oldest first, so a reconciled snapshot's version of
    an event becomes the latest revision. NewsDB stamps each revision with
    its own ingestion clock and skips byte-identical repeats, so re-running a
    sync is idempotent.

    A story that a second source delivers under another ``dedup_key`` is left
    out (``stories.earlier_copies``); under the same key it is a revision. With
    ``since``, only the snapshots read are compared, not the store.
    """
    descriptor = descriptor_for(provider, dataset_id)
    if descriptor.record_kind is not RecordKind.NEWS_EVENT:
        raise ProviderError(
            f"{dataset_id!r} holds {descriptor.record_kind.value} records, not news events"
        )
    if asof is not None and db.count():
        # Replaying an older view into a store that already holds newer
        # revisions would make its "current" rows regress.
        raise ProviderError("an as-of sync needs an empty NewsDB (build a replay store)")
    report = NewsSyncReport(provider_id=provider.provider_id, dataset_id=dataset_id)
    listed = list(provider.list_snapshots(dataset_id, since=since, until=asof))
    report.snapshots_listed = len(listed)
    selected = select_snapshots_asof(listed, asof)
    chosen = {m.snapshot_id for m in selected}
    report.snapshots_superseded = [m.snapshot_id for m in listed if m.snapshot_id not in chosen]
    batch: list[NewsEvent] = []
    for manifest in selected:
        snapshot = provider.read_snapshot(dataset_id, manifest.snapshot_id)
        report.snapshots_used.append(manifest.snapshot_id)
        if manifest.status.value != "complete":
            report.partial_snapshots.append(manifest.snapshot_id)
        events = [r for r in snapshot.records if isinstance(r, NewsEvent)]
        report.events_read += len(events)
        batch.extend(events)
    copies = earlier_copies(batch)
    kept = [e for e, i in zip(batch, copies, strict=True)
            if i is None or batch[i].dedup_key == e.dedup_key]
    report.events_repeated = len(batch) - len(kept)
    batch = kept
    if batch:
        db.upsert_many(batch)
        report.events_submitted = len(batch)
    return report
