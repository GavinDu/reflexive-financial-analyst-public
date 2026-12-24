"""The provider contract: what any data feed must implement to plug in.

A provider is any object with a ``provider_id`` and three read-only methods.
It may live outside this repository (for example in a private package that
serves private datasets); the core only ever talks to it through this
interface, and :func:`check_provider_conformance` lets the provider's own test
suite prove it honours the contract without shipping any data here.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Protocol, runtime_checkable

from .schema import (
    DatasetDescriptor,
    Snapshot,
    SnapshotManifest,
    Visibility,
    _aware_utc,
)


class ProviderError(RuntimeError):
    """A provider could not serve a dataset or snapshot as the contract requires."""


@runtime_checkable
class DataProvider(Protocol):
    """Read-only source of immutable dataset snapshots."""

    provider_id: str

    def datasets(self) -> Sequence[DatasetDescriptor]:
        """Every dataset this provider serves."""
        ...

    def list_snapshots(
        self,
        dataset_id: str,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> Sequence[SnapshotManifest]:
        """Manifests with ``since <= generated_at <= until``, oldest first."""
        ...

    def read_snapshot(self, dataset_id: str, snapshot_id: str) -> Snapshot:
        """One snapshot with validated records; raise ProviderError if absent."""
        ...


def descriptor_for(provider: DataProvider, dataset_id: str) -> DatasetDescriptor:
    for descriptor in provider.datasets():
        if descriptor.dataset_id == dataset_id:
            return descriptor
    raise ProviderError(f"provider {provider.provider_id!r} has no dataset {dataset_id!r}")


# snapshot-selection/2 (2026-12-24): a snapshot replaces an earlier one of the same
# window only when the same source collected both. Under /1 any later snapshot of
# the window did, so of three sources for one day only the last was kept.
SelectionRule = Literal["snapshot-selection/1", "snapshot-selection/2"]
SELECTION_RULE: SelectionRule = "snapshot-selection/2"


def replaced_snapshots(
    known: Iterable[SnapshotManifest], *, rule: SelectionRule = SELECTION_RULE
) -> dict[str, str]:
    """Snapshot id -> id of the later snapshot that replaces it. Give them oldest first."""
    replaced: dict[str, str] = {}
    latest: dict[tuple, SnapshotManifest] = {}
    for manifest in known:
        for old in manifest.supersedes:
            replaced.setdefault(old, manifest.snapshot_id)
        if manifest.window is not None:
            producer = manifest.producer if rule == "snapshot-selection/2" else None
            previous = latest.get((producer, manifest.window))
            if previous is not None:
                replaced.setdefault(previous.snapshot_id, manifest.snapshot_id)
            latest[producer, manifest.window] = manifest
    return replaced


def select_snapshots_asof(
    manifests: Iterable[SnapshotManifest],
    asof: datetime | str | None = None,
    *,
    rule: SelectionRule = SELECTION_RULE,
) -> list[SnapshotManifest]:
    """Snapshots a decision at ``asof`` could have used, oldest first.

    A snapshot generated after ``asof`` is excluded. Among the rest, a
    snapshot is dropped when a later one (still not after ``asof``) either
    lists it in ``supersedes`` or is the same ``producer`` collecting exactly
    the same window again: the later one is that source's reconciled view.
    Snapshots that name no producer count as one source. Another source's
    snapshot of the window is kept; what the two repeat is a question of
    stories, not of snapshots (see ``stories``).
    """
    cutoff = _aware_utc(asof, "asof") if asof is not None else None
    known = [m for m in manifests if cutoff is None or m.generated_at <= cutoff]
    known.sort(key=lambda m: (m.generated_at, m.snapshot_id))
    replaced = replaced_snapshots(known, rule=rule)
    return [m for m in known if m.snapshot_id not in replaced]


@dataclass
class ConformanceReport:
    provider_id: str
    datasets_checked: int = 0
    snapshots_checked: int = 0
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def summary(self) -> str:
        head = (
            f"provider {self.provider_id!r}: {self.datasets_checked} datasets, "
            f"{self.snapshots_checked} snapshots checked, "
            f"{len(self.problems)} problems"
        )
        return "\n".join([head, *(f"  - {p}" for p in self.problems)])


def check_provider_conformance(
    provider: object, *, max_snapshots_per_dataset: int | None = 5
) -> ConformanceReport:
    """Exercise a provider against the contract and report every violation.

    Reads at most ``max_snapshots_per_dataset`` of the newest snapshots per
    dataset (``None`` reads all), twice each, to check determinism.
    """
    pid = str(getattr(provider, "provider_id", "<missing provider_id>"))
    report = ConformanceReport(provider_id=pid)
    if not isinstance(provider, DataProvider):
        report.problems.append("object does not implement the DataProvider protocol")
        return report
    try:
        descriptors = list(provider.datasets())
    except Exception as exc:  # noqa: BLE001 - report, never crash the checker
        report.problems.append(f"datasets() raised {type(exc).__name__}: {exc}")
        return report
    seen: set[str] = set()
    for d in descriptors:
        if not isinstance(d, DatasetDescriptor):
            report.problems.append("datasets() returned a non-DatasetDescriptor")
            continue
        report.datasets_checked += 1
        if d.provider_id != pid:
            report.problems.append(
                f"dataset {d.dataset_id!r} declares provider {d.provider_id!r}"
            )
        if d.dataset_id in seen:
            report.problems.append(f"dataset id {d.dataset_id!r} is not unique")
        seen.add(d.dataset_id)
        _check_dataset(provider, d, report, max_snapshots_per_dataset)
    return report


def _check_dataset(
    provider: DataProvider,
    d: DatasetDescriptor,
    report: ConformanceReport,
    limit: int | None,
) -> None:
    where = f"{d.dataset_id}"
    try:
        manifests = list(provider.list_snapshots(d.dataset_id))
    except Exception as exc:  # noqa: BLE001
        report.problems.append(f"{where}: list_snapshots raised {type(exc).__name__}: {exc}")
        return
    ids = [m.snapshot_id for m in manifests]
    if len(ids) != len(set(ids)):
        report.problems.append(f"{where}: snapshot ids are not unique")
    order = [(m.generated_at, m.snapshot_id) for m in manifests]
    if order != sorted(order):
        report.problems.append(f"{where}: snapshots are not listed oldest first")
    for m in manifests:
        if (m.provider_id, m.dataset_id) != (d.provider_id, d.dataset_id):
            report.problems.append(f"{where}/{m.snapshot_id}: manifest names another dataset")
    if manifests:
        middle = manifests[len(manifests) // 2].generated_at
        try:
            later = list(provider.list_snapshots(d.dataset_id, since=middle))
        except Exception as exc:  # noqa: BLE001
            report.problems.append(f"{where}: list_snapshots(since=...) raised {exc}")
        else:
            if any(m.generated_at < middle for m in later):
                report.problems.append(f"{where}: list_snapshots ignores 'since'")
    try:
        provider.read_snapshot(d.dataset_id, "\x00no-such-snapshot")
    except ProviderError:
        pass
    except Exception as exc:  # noqa: BLE001
        report.problems.append(
            f"{where}: missing snapshot raised {type(exc).__name__}, not ProviderError"
        )
    else:
        report.problems.append(f"{where}: missing snapshot did not raise ProviderError")
    sample = manifests if limit is None else manifests[-limit:]
    for m in sample:
        _check_snapshot(provider, d, m, report)


def _check_snapshot(
    provider: DataProvider,
    d: DatasetDescriptor,
    m: SnapshotManifest,
    report: ConformanceReport,
) -> None:
    where = f"{d.dataset_id}/{m.snapshot_id}"
    try:
        first = provider.read_snapshot(d.dataset_id, m.snapshot_id)
        second = provider.read_snapshot(d.dataset_id, m.snapshot_id)
    except Exception as exc:  # noqa: BLE001
        report.problems.append(f"{where}: read_snapshot raised {type(exc).__name__}: {exc}")
        return
    report.snapshots_checked += 1
    if not isinstance(first, Snapshot):
        report.problems.append(f"{where}: read_snapshot did not return a Snapshot")
        return
    if first.manifest != m:
        report.problems.append(f"{where}: read manifest differs from listed manifest")
    if first.descriptor != d:
        report.problems.append(f"{where}: snapshot carries a different descriptor")
    if first != second:
        report.problems.append(f"{where}: two reads of an immutable snapshot differ")
    if d.visibility is Visibility.PRIVATE:
        for record in first.records:
            if getattr(record, "redistribution_allowed", False):
                report.problems.append(
                    f"{where}: private dataset carries a redistributable record"
                )
                break
