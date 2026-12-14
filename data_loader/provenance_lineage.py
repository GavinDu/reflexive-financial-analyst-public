"""Provider-neutral provenance envelope with verifiable transformation lineage.

Issue #33. Point-in-time source vintages (``data_loader.source_vintage``) and
provider snapshots (``data_loader.providers``) say where raw data came from.
This module follows the data *after* that: every transformation (symbol
mapping, timezone or frequency conversion, corporate-action adjustment,
feature construction) is a :class:`LineageStep` that names its parents by
digest and its output by digest. A report carries the envelope, or only its
:meth:`ProvenanceEnvelope.public_summary`, and anyone holding the inputs can
walk the chain from the final digest back to the source snapshots.

Timestamp semantics (all UTC, offset required)
----------------------------------------------
* ``SourceRef.generated_at``: when the provider produced the snapshot (its
  knowledge time). Event and publication times live on the records.
* ``SourceRef.ingested_at``: when RFA ingested it. Vendor availability alone
  is never enough; ingestion must precede the decision cutoff.
* ``LineageStep.performed_at``: when the transformation ran.
* ``ProvenanceEnvelope.decision_asof``: the cutoff the output serves. Every
  source must have been generated and ingested by then.

Completeness
------------
:meth:`ProvenanceEnvelope.completeness_problems` lists what is missing before
an output may claim complete provenance: provider and dataset identity,
instrument mapping, frequency, timezone and calendar, ingestion time, a
passed validation result, and a known licence for anything redistributable.
Synthetic and locally observed sources stay labelled as such; they never
count as vendor attested.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from enum import Enum
from hashlib import sha256
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "rfa/provenance-envelope/1"

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SLUG = re.compile(r"^[a-z0-9][a-z0-9_.:/-]{0,127}$")
_UNKNOWN_LICENSES = {"", "unknown", "unverified"}


def canonical_sha256(obj: Any) -> str:
    """SHA-256 of canonical JSON (sorted keys, no whitespace, no NaN)."""
    body = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
    )
    return sha256(body.encode()).hexdigest()


def _utc(value: Any, field: str) -> Any:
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


def _digest(value: str, field: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _slug(value: str, field: str) -> str:
    if not isinstance(value, str) or not _SLUG.fullmatch(value):
        raise ValueError(f"{field} must be a lowercase identifier")
    return value


class Attestation(str, Enum):
    """How the source's availability time is known."""

    VENDOR_ATTESTED = "vendor_attested"
    LOCAL_FIRST_OBSERVED = "local_first_observed"
    SYNTHETIC = "synthetic"


class ValidationStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    NOT_RUN = "not_run"


class SourceRef(BaseModel):
    """One immutable source snapshot an output depends on."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider_id: str
    dataset_id: str
    snapshot_id: str = Field(min_length=1, max_length=256)
    content_sha256: str
    provider_revision: str | None = None
    generated_at: datetime
    ingested_at: datetime | None = None
    ingestion_id: str | None = None
    attestation: Attestation
    license_id: str = "unknown"
    redistribution_allowed: bool = False

    @field_validator("provider_id", "dataset_id")
    @classmethod
    def _ids(cls, value, info):
        return _slug(value, info.field_name)

    @field_validator("content_sha256")
    @classmethod
    def _content(cls, value):
        return _digest(value, "content_sha256")

    @field_validator("generated_at", "ingested_at", mode="before")
    @classmethod
    def _times(cls, value, info):
        return _utc(value, info.field_name)

    @model_validator(mode="after")
    def _consistent(self):
        if self.ingested_at is not None and self.ingested_at < self.generated_at:
            raise ValueError("a source cannot be ingested before it was generated")
        if self.redistribution_allowed and (
            self.license_id.strip().lower() in _UNKNOWN_LICENSES
        ):
            raise ValueError("redistribution requires a known license_id")
        return self

    @property
    def digest(self) -> str:
        return canonical_sha256(self.model_dump(mode="json"))

    @classmethod
    def from_snapshot(
        cls,
        snapshot,
        *,
        attestation: Attestation,
        ingested_at: datetime | str | None = None,
        ingestion_id: str | None = None,
    ) -> SourceRef:
        """Build from a ``data_loader.providers.Snapshot`` (descriptor + manifest)."""
        d, m = snapshot.descriptor, snapshot.manifest
        return cls(
            provider_id=m.provider_id,
            dataset_id=m.dataset_id,
            snapshot_id=m.snapshot_id,
            content_sha256=m.content_sha256,
            provider_revision=m.source_revision,
            generated_at=m.generated_at,
            ingested_at=ingested_at,
            ingestion_id=ingestion_id,
            attestation=attestation,
            license_id=d.license_id,
            redistribution_allowed=d.redistribution_allowed,
        )

    @classmethod
    def from_source_use_receipt(cls, use, *, dataset_id: str) -> SourceRef:
        """Build from a verified ``data_loader.source_vintage.SourceUseReceipt``.

        The use receipt is re-verified first. Vendor-attested availability maps
        to ``VENDOR_ATTESTED``; anything else stays ``LOCAL_FIRST_OBSERVED``.
        """
        from data_loader.source_vintage import verify_source_use_receipt

        verify_source_use_receipt(use)
        v = use.vintage
        generated = v.first_available_at or v.source_published_at or v.ingested_at
        return cls(
            provider_id=v.source_id.lower(),
            dataset_id=dataset_id,
            snapshot_id=f"{v.observation_id}@{v.revision_id}",
            content_sha256=v.content_sha256,
            provider_revision=v.source_version,
            generated_at=generated,
            ingested_at=v.ingested_at,
            ingestion_id=v.source_receipt_sha256,
            attestation=(
                Attestation.VENDOR_ATTESTED
                if v.vendor_first_available_attested
                else Attestation.LOCAL_FIRST_OBSERVED
            ),
            license_id=v.license_id,
            redistribution_allowed=v.redistribution_allowed,
        )


class LineageStep(BaseModel):
    """One transformation: parents (by digest) -> output (by digest)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    transform_id: str
    transform_version: str = Field(min_length=1, max_length=64)
    parents: tuple[str, ...] = Field(min_length=1)
    output_sha256: str
    params_sha256: str | None = None
    performed_at: datetime

    @field_validator("transform_id")
    @classmethod
    def _tid(cls, value):
        return _slug(value, "transform_id")

    @field_validator("parents")
    @classmethod
    def _parents(cls, value):
        for p in value:
            _digest(p, "parents")
        if len(set(value)) != len(value):
            raise ValueError("a step lists the same parent twice")
        return value

    @field_validator("output_sha256", "params_sha256")
    @classmethod
    def _out(cls, value, info):
        return None if value is None else _digest(value, info.field_name)

    @field_validator("performed_at", mode="before")
    @classmethod
    def _time(cls, value):
        return _utc(value, "performed_at")

    @property
    def digest(self) -> str:
        return canonical_sha256(self.model_dump(mode="json"))


class DataSemantics(BaseModel):
    """What the output's rows mean: instruments, frequency, clock, calendar."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    instrument_map: dict[str, str] = Field(
        default_factory=dict
    )  # canonical -> provider symbol
    frequency: str = ""  # e.g. "1d", "1h", "event"
    timezone: str = (
        ""  # IANA name the timestamps were normalised from, e.g. "America/New_York"
    )
    calendar: str = ""  # e.g. "XNYS", "24x7"


class ValidationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: ValidationStatus = ValidationStatus.NOT_RUN
    rules_sha256: str | None = None
    results_sha256: str | None = None

    @field_validator("rules_sha256", "results_sha256")
    @classmethod
    def _digests(cls, value, info):
        return None if value is None else _digest(value, info.field_name)


class LineageError(ValueError):
    """The lineage does not verify."""


class ProvenanceEnvelope(BaseModel):
    """Sources, semantics, validation and ordered transformations of one output."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = SCHEMA_VERSION
    sources: tuple[SourceRef, ...] = Field(min_length=1)
    steps: tuple[LineageStep, ...] = ()
    semantics: DataSemantics = Field(default_factory=DataSemantics)
    validation: ValidationResult = Field(default_factory=ValidationResult)
    decision_asof: datetime | None = None

    @field_validator("decision_asof", mode="before")
    @classmethod
    def _asof(cls, value):
        return _utc(value, "decision_asof")

    @model_validator(mode="after")
    def _verify(self):
        if self.schema_version != SCHEMA_VERSION:
            raise LineageError(f"unsupported provenance schema {self.schema_version!r}")
        known = set()
        for s in self.sources:
            if s.digest in known:
                raise LineageError(f"source {s.snapshot_id!r} is listed twice")
            known.add(s.digest)
        last_time = None
        for i, step in enumerate(self.steps):
            unknown = [p for p in step.parents if p not in known]
            if unknown:
                raise LineageError(
                    f"step {i} ({step.transform_id}) names a parent that is neither a "
                    "source nor an earlier output"
                )
            if step.output_sha256 in known:
                raise LineageError(
                    f"step {i} ({step.transform_id}) reuses an existing digest"
                )
            if last_time is not None and step.performed_at < last_time:
                raise LineageError(
                    f"step {i} ({step.transform_id}) ran before its predecessor"
                )
            last_time = step.performed_at
            known.add(step.output_sha256)
        if self.decision_asof is not None:
            for s in self.sources:
                if s.generated_at > self.decision_asof:
                    raise LineageError(
                        f"source {s.snapshot_id!r} was generated after the decision cutoff"
                    )
                if s.ingested_at is not None and s.ingested_at > self.decision_asof:
                    raise LineageError(
                        f"source {s.snapshot_id!r} was ingested after the decision cutoff"
                    )
        return self

    # -- building ------------------------------------------------------------

    @classmethod
    def from_sources(cls, *sources: SourceRef, **kwargs) -> ProvenanceEnvelope:
        return cls(sources=tuple(sources), **kwargs)

    def then(
        self,
        transform_id: str,
        transform_version: str,
        output_sha256: str,
        *,
        performed_at: datetime | str,
        parents: tuple[str, ...] | None = None,
        params: Any = None,
    ) -> ProvenanceEnvelope:
        """A new envelope with one more step (parents default to the current output)."""
        step = LineageStep(
            transform_id=transform_id,
            transform_version=transform_version,
            parents=parents or self.output_parents(),
            output_sha256=output_sha256,
            params_sha256=None if params is None else canonical_sha256(params),
            performed_at=performed_at,
        )
        return self.model_copy(update={"steps": (*self.steps, step)}).revalidate()

    def with_semantics(self, **kwargs) -> ProvenanceEnvelope:
        return self.model_copy(
            update={"semantics": self.semantics.model_copy(update=kwargs)}
        ).revalidate()

    def with_validation(
        self, status: ValidationStatus | str, *, rules: Any, results: Any
    ) -> ProvenanceEnvelope:
        result = ValidationResult(
            status=ValidationStatus(status),
            rules_sha256=canonical_sha256(rules),
            results_sha256=canonical_sha256(results),
        )
        return self.model_copy(update={"validation": result}).revalidate()

    def revalidate(self) -> ProvenanceEnvelope:
        """``model_copy`` skips validators; rebuild so every change is checked."""
        return type(self).model_validate(self.model_dump(mode="json"))

    # -- reading -------------------------------------------------------------

    def output_parents(self) -> tuple[str, ...]:
        if self.steps:
            return (self.steps[-1].output_sha256,)
        return tuple(s.digest for s in self.sources)

    @property
    def output_sha256(self) -> str | None:
        return self.steps[-1].output_sha256 if self.steps else None

    @property
    def lineage_sha256(self) -> str:
        """One digest over the whole envelope; any edit changes it."""
        return canonical_sha256(self.model_dump(mode="json"))

    def trace(self, digest: str) -> list[SourceRef]:
        """Walk from an output (or source) digest back to the sources it rests on."""
        by_output = {s.output_sha256: s for s in self.steps}
        by_source = {s.digest: s for s in self.sources}
        found: dict[str, SourceRef] = {}
        pending = [digest]
        seen = set()
        while pending:
            d = pending.pop()
            if d in seen:
                continue
            seen.add(d)
            if d in by_source:
                found[d] = by_source[d]
            elif d in by_output:
                pending.extend(by_output[d].parents)
            else:
                raise LineageError("digest is not part of this lineage")
        return sorted(
            found.values(), key=lambda s: (s.provider_id, s.dataset_id, s.snapshot_id)
        )

    def verify_output(self, digest: str) -> None:
        """Raise unless ``digest`` is this envelope's final output."""
        expected = self.output_sha256
        if expected is None or digest != expected:
            raise LineageError("output digest does not match the end of the lineage")

    def completeness_problems(self) -> list[str]:
        """Why this output may not claim complete provenance (empty = complete)."""
        problems = []
        for s in self.sources:
            where = f"{s.provider_id}/{s.dataset_id}/{s.snapshot_id}"
            if s.ingested_at is None:
                problems.append(f"ingestion_time_missing:{where}")
            if s.attestation is not Attestation.VENDOR_ATTESTED:
                problems.append(f"not_vendor_attested:{where}")
        sem = self.semantics
        if not sem.instrument_map:
            problems.append("instrument_map_missing")
        if not sem.frequency:
            problems.append("frequency_missing")
        if not sem.timezone:
            problems.append("timezone_missing")
        if not sem.calendar:
            problems.append("calendar_missing")
        if self.validation.status is not ValidationStatus.PASSED:
            problems.append(f"validation_{self.validation.status.value}")
        if self.decision_asof is None:
            problems.append("decision_asof_missing")
        return problems

    @property
    def redistributable(self) -> bool:
        """Only when every source may be redistributed under a known licence."""
        return all(
            s.redistribution_allowed
            and s.license_id.strip().lower() not in _UNKNOWN_LICENSES
            for s in self.sources
        )

    def public_summary(self) -> dict:
        """Bounded identity and digests for reports: no payloads, params or symbols."""
        return {
            "schema": SCHEMA_VERSION,
            "lineage_sha256": self.lineage_sha256,
            "output_sha256": self.output_sha256,
            "decision_asof": self.decision_asof.isoformat()
            if self.decision_asof
            else None,
            "sources": [
                {
                    "provider_id": s.provider_id,
                    "dataset_id": s.dataset_id,
                    "snapshot_id": s.snapshot_id,
                    "content_sha256": s.content_sha256,
                    "attestation": s.attestation.value,
                }
                for s in sorted(
                    self.sources,
                    key=lambda s: (s.provider_id, s.dataset_id, s.snapshot_id),
                )
            ],
            "transforms": [
                f"{s.transform_id}@{s.transform_version}" for s in self.steps
            ],
            "validation": self.validation.status.value,
            "complete": not self.completeness_problems(),
            "redistributable": self.redistributable,
        }


def summarize_lineage(raw: Any) -> dict | None:
    """Re-verify an envelope dict (e.g. from ``MarketState.data_provenance``) and summarise it.

    Returns ``None`` when absent; an envelope that does not verify is reported
    as ``{"verified": False}`` rather than trusted.
    """
    if raw is None:
        return None
    try:
        envelope = (
            raw
            if isinstance(raw, ProvenanceEnvelope)
            else ProvenanceEnvelope.model_validate(raw)
        )
    except (ValueError, TypeError):
        return {"verified": False}
    return {"verified": True, **envelope.public_summary()}


# -- source-use receipts -> envelope sources ----------------------------------


def sources_from_uses(uses_by_dataset: dict[str, Any]) -> tuple[SourceRef, ...]:
    """Group verified ``SourceUseReceipt`` objects into envelope sources.

    A state built from thousands of per-observation receipts would make an
    unreadable envelope, so receipts are grouped by dataset, source, version,
    licence and attestation. Each group's ``content_sha256`` is the digest of
    its sorted use-receipt digests and ``ingestion_id`` the digest of its
    sorted source-receipt digests, so the group can be re-derived from the
    persisted receipt records (:func:`check_sources_from_uses`).
    ``generated_at`` is the earliest availability in the group and
    ``ingested_at`` the latest ingestion.
    """
    groups: dict[tuple, list] = {}
    for dataset_id, uses in uses_by_dataset.items():
        for use in uses:
            v = use.vintage
            attestation = (
                Attestation.VENDOR_ATTESTED
                if v.vendor_first_available_attested
                else Attestation.LOCAL_FIRST_OBSERVED
            )
            key = (
                dataset_id,
                v.source_id.lower(),
                v.source_version,
                v.license_id,
                bool(v.redistribution_allowed),
                attestation,
            )
            groups.setdefault(key, []).append(use)
    refs = []
    for key in sorted(groups, key=lambda k: tuple(str(part) for part in k)):
        dataset_id, source_id, version, license_id, redistributable, attestation = key
        uses = groups[key]
        refs.append(
            SourceRef(
                provider_id=source_id,
                dataset_id=dataset_id,
                snapshot_id=f"uses:{version}:{attestation.value}:{len(uses)}",
                content_sha256=canonical_sha256(
                    sorted(u.use_receipt_sha256 for u in uses)
                ),
                provider_revision=version,
                generated_at=min(
                    u.vintage.first_available_at
                    or u.vintage.source_published_at
                    or u.vintage.ingested_at
                    for u in uses
                ),
                ingested_at=max(u.vintage.ingested_at for u in uses),
                ingestion_id=canonical_sha256(
                    sorted(u.vintage.source_receipt_sha256 for u in uses)
                ),
                attestation=attestation,
                license_id=license_id,
                redistribution_allowed=redistributable,
            )
        )
    return tuple(refs)


def check_sources_from_uses(
    envelope: ProvenanceEnvelope, uses_by_dataset: dict[str, Any]
) -> list[str]:
    """Problems when the envelope's sources do not match these receipts exactly."""
    expected = {s.digest for s in sources_from_uses(uses_by_dataset)}
    actual = {s.digest for s in envelope.sources}
    problems = []
    if actual - expected:
        problems.append(f"sources_without_receipts:{len(actual - expected)}")
    if expected - actual:
        problems.append(f"receipts_missing_from_lineage:{len(expected - actual)}")
    return problems
