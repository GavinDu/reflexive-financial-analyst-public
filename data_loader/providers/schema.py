"""Provider-neutral data model for every dataset the analyst core consumes.

The public repository owns *shapes*, never *data*. A dataset is described by a
:class:`DatasetDescriptor`; a provider publishes it as a sequence of immutable
:class:`Snapshot` objects, each carrying a :class:`SnapshotManifest` (identity,
knowledge time, collection window, completeness and provenance) plus typed
records. Record shapes reuse the canonical models that the core already
validates against, so there is one implementation per record type:

* ``news_event``  -> :class:`data_loader.news.NewsEvent`
* ``observation`` -> :class:`data_loader.vintages.VintageValue`

Point-in-time rule: a record is knowable only from its snapshot's
``generated_at``. ``published_at`` says when the world produced the fact;
``generated_at`` says when *this pipeline* could have seen it.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from data_loader.news import NewsEvent
from data_loader.vintages import VintageValue

CONTRACT_VERSION = "rfa/data-contract/1"

_SLUG = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,127}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_UNKNOWN_LICENSES = {"", "unknown", "unverified"}


class RecordKind(str, Enum):
    """Record families a provider may publish."""

    NEWS_EVENT = "news_event"
    OBSERVATION = "observation"


RECORD_MODELS: dict[RecordKind, type[BaseModel]] = {
    RecordKind.NEWS_EVENT: NewsEvent,
    RecordKind.OBSERVATION: VintageValue,
}

# Bump a kind's version only when its record model changes incompatibly.
RECORD_SCHEMA_VERSIONS: dict[RecordKind, int] = {
    RecordKind.NEWS_EVENT: 1,
    RecordKind.OBSERVATION: 1,
}


class Visibility(str, Enum):
    """Whether a dataset's records may appear in public artifacts."""

    PUBLIC = "public"
    PRIVATE = "private"


class SnapshotStatus(str, Enum):
    """Provider-neutral completeness of one snapshot."""

    COMPLETE = "complete"
    PARTIAL = "partial"
    EMPTY = "empty"


def _aware_utc(value: Any, field: str) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{field} must be an ISO-8601 timestamp") from exc
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError(f"{field} requires an explicit UTC offset")
    return value.astimezone(UTC)


def _slug(value: str, field: str) -> str:
    if not isinstance(value, str) or not _SLUG.fullmatch(value):
        raise ValueError(
            f"{field} must be a lowercase slug (a-z, 0-9, '.', '_', '-'), "
            "at most 128 characters"
        )
    return value


class DatasetDescriptor(BaseModel):
    """Static description of one dataset a provider serves."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    contract_version: str = CONTRACT_VERSION
    provider_id: str
    dataset_id: str
    record_kind: RecordKind
    record_schema_version: int = Field(ge=1)
    title: str = Field(min_length=1)
    description: str = ""
    visibility: Visibility = Visibility.PRIVATE
    license_id: str = "unknown"
    redistribution_allowed: bool = False
    cadence: str = ""  # free text, e.g. "daily ~08:30 UTC"

    @field_validator("provider_id", "dataset_id")
    @classmethod
    def _ids_are_slugs(cls, value, info):
        return _slug(value, info.field_name)

    @model_validator(mode="after")
    def _consistent(self):
        if self.contract_version != CONTRACT_VERSION:
            raise ValueError(
                f"unsupported contract version {self.contract_version!r}; "
                f"expected {CONTRACT_VERSION!r}"
            )
        expected = RECORD_SCHEMA_VERSIONS[self.record_kind]
        if self.record_schema_version != expected:
            raise ValueError(
                f"{self.record_kind.value} record schema version "
                f"{self.record_schema_version} is not supported (expected {expected})"
            )
        if self.redistribution_allowed:
            if self.visibility is Visibility.PRIVATE:
                raise ValueError("a private dataset cannot be redistributable")
            if self.license_id.strip().lower() in _UNKNOWN_LICENSES:
                raise ValueError("redistribution requires a known license_id")
        return self

    @property
    def record_model(self) -> type[BaseModel]:
        return RECORD_MODELS[self.record_kind]


class SnapshotManifest(BaseModel):
    """Identity, knowledge time and provenance of one immutable snapshot."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider_id: str
    dataset_id: str
    snapshot_id: str = Field(min_length=1, max_length=256)
    generated_at: datetime
    window_start: datetime | None = None
    window_end: datetime | None = None
    status: SnapshotStatus
    native_status: str = ""
    record_count: int = Field(ge=0)
    content_sha256: str
    source_revision: str | None = None  # e.g. the provider repo's commit
    supersedes: tuple[str, ...] = ()
    source_status: dict[str, Any] = Field(default_factory=dict)
    limitations: tuple[str, ...] = ()

    @field_validator("provider_id", "dataset_id")
    @classmethod
    def _ids_are_slugs(cls, value, info):
        return _slug(value, info.field_name)

    @field_validator("generated_at", "window_start", "window_end", mode="before")
    @classmethod
    def _timestamps(cls, value, info):
        return _aware_utc(value, info.field_name)

    @field_validator("content_sha256")
    @classmethod
    def _digest(cls, value):
        if not _SHA256.fullmatch(value):
            raise ValueError("content_sha256 must be a lowercase SHA-256 digest")
        return value

    @model_validator(mode="after")
    def _consistent(self):
        if (self.window_start is None) != (self.window_end is None):
            raise ValueError("window_start and window_end must be given together")
        if self.window_start is not None:
            if self.window_start > self.window_end:
                raise ValueError("window_start is after window_end")
            if self.window_end > self.generated_at:
                raise ValueError(
                    "a snapshot cannot cover a window that closes after it was generated"
                )
        if (self.status is SnapshotStatus.EMPTY) != (self.record_count == 0):
            raise ValueError("status 'empty' must match a record_count of zero")
        if self.snapshot_id in self.supersedes:
            raise ValueError("a snapshot cannot supersede itself")
        return self

    @property
    def window(self) -> tuple[datetime, datetime] | None:
        if self.window_start is None:
            return None
        return (self.window_start, self.window_end)


class Snapshot(BaseModel):
    """A manifest plus its typed records, validated together."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    descriptor: DatasetDescriptor
    manifest: SnapshotManifest
    records: tuple[BaseModel, ...]

    @model_validator(mode="after")
    def _consistent(self):
        d, m = self.descriptor, self.manifest
        if (d.provider_id, d.dataset_id) != (m.provider_id, m.dataset_id):
            raise ValueError("snapshot manifest belongs to a different dataset")
        if len(self.records) != m.record_count:
            raise ValueError(
                f"manifest declares {m.record_count} records, snapshot has "
                f"{len(self.records)}"
            )
        model = d.record_model
        for i, record in enumerate(self.records):
            if type(record) is not model:
                raise ValueError(
                    f"record {i} is {type(record).__name__}, expected {model.__name__}"
                )
            known_at = getattr(record, "fetched_at", None)
            if known_at is not None and known_at > m.generated_at:
                raise ValueError(
                    f"record {i} was fetched after its snapshot was generated"
                )
            published = getattr(record, "published_at", None)
            if (
                published is not None
                and m.window is not None
                and d.record_kind is RecordKind.NEWS_EVENT
                and not (m.window_start <= published <= m.window_end)
            ):
                raise ValueError(
                    f"record {i} was published outside the snapshot window"
                )
        return self


def export_json_schemas() -> dict[str, dict[str, Any]]:
    """JSON Schemas for non-Python providers, keyed by file name."""
    schemas: dict[str, dict[str, Any]] = {
        "dataset-descriptor.schema.json": DatasetDescriptor.model_json_schema(),
        "snapshot-manifest.schema.json": SnapshotManifest.model_json_schema(),
    }
    for kind, model in RECORD_MODELS.items():
        version = RECORD_SCHEMA_VERSIONS[kind]
        name = f"record-{kind.value.replace('_', '-')}.v{version}.schema.json"
        schemas[name] = model.model_json_schema(mode="validation")
    for name, schema in schemas.items():
        schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
        schema["$id"] = f"rfa/data-contract/1/{name}"
    return schemas
