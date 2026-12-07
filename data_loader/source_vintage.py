"""Provider-neutral source vintage and point-in-time availability receipts.

Local ingestion timestamps are not vendor first-known attestations. Historical
point-in-time selection requires an externally attested availability time by
default; local first-observed timestamps are allowed only through an explicit
opt-in and only when ingestion preceded the decision cutoff.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime
from hashlib import sha256
import json
import re
from typing import Iterable

_HASH = re.compile(r"[0-9a-f]{64}")
_UNKNOWN = {"", "unknown", "unverified", "unversioned"}


def _utc(value: datetime | str | None, field: str, *, optional: bool = False):
    if value is None and optional:
        return None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"invalid {field} timestamp") from exc
    else:
        raise TypeError(f"{field} must be an aware datetime or ISO timestamp")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return parsed.astimezone(UTC)


def _valid_hash(value: object, field: str, *, optional: bool = False) -> str | None:
    if optional and value is None:
        return None
    if not isinstance(value, str) or not _HASH.fullmatch(value):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _digest(payload: dict) -> str:
    raw = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return sha256(raw).hexdigest()


def _vintage_payload(vintage: "SourceVintage") -> dict:
    return {
        "schema": "rfa/source-vintage/1",
        "source_id": vintage.source_id,
        "source_version": vintage.source_version,
        "observation_id": vintage.observation_id,
        "event_time": vintage.event_time.isoformat(),
        "source_published_at": (
            vintage.source_published_at.isoformat()
            if vintage.source_published_at else None
        ),
        "first_available_at": (
            vintage.first_available_at.isoformat()
            if vintage.first_available_at else None
        ),
        "ingested_at": vintage.ingested_at.isoformat(),
        "revision_id": vintage.revision_id,
        "license_id": vintage.license_id,
        "license_terms_sha256": vintage.license_terms_sha256,
        "redistribution_allowed": vintage.redistribution_allowed,
        "attribution_required": vintage.attribution_required,
        "content_sha256": vintage.content_sha256,
        "vendor_first_available_attested": vintage.vendor_first_available_attested,
        "availability_evidence_sha256": vintage.availability_evidence_sha256,
    }


@dataclass(frozen=True, slots=True)
class SourceVintage:
    """Immutable identity and provenance for one source observation revision."""

    source_id: str
    source_version: str
    observation_id: str
    event_time: datetime
    source_published_at: datetime | None
    first_available_at: datetime | None
    ingested_at: datetime
    revision_id: str
    license_id: str
    license_terms_sha256: str | None
    redistribution_allowed: bool
    attribution_required: bool
    content_sha256: str
    vendor_first_available_attested: bool
    availability_evidence_sha256: str | None
    source_receipt_sha256: str


@dataclass(frozen=True, slots=True)
class SourceUseReceipt:
    """A verified vintage selected for one explicit decision-time cutoff."""

    vintage: SourceVintage
    decision_asof: datetime
    availability_basis: str
    use_receipt_sha256: str


def make_source_vintage(
    *,
    source_id: str,
    source_version: str,
    observation_id: str,
    event_time: datetime | str,
    source_published_at: datetime | str | None,
    first_available_at: datetime | str | None,
    ingested_at: datetime | str,
    revision_id: str,
    license_id: str,
    license_terms_sha256: str | None,
    redistribution_allowed: bool,
    attribution_required: bool,
    content_sha256: str,
    vendor_first_available_attested: bool = False,
    availability_evidence_sha256: str | None = None,
) -> SourceVintage:
    """Create a validated immutable source-vintage receipt.

    Missing source publication or first-availability timestamps are preserved
    as unknown; they are never inferred from event time or local ingestion.
    """
    text_fields = {
        "source_id": source_id,
        "source_version": source_version,
        "observation_id": observation_id,
        "revision_id": revision_id,
        "license_id": license_id,
    }
    if any(not isinstance(value, str) or not value.strip() for value in text_fields.values()):
        raise ValueError("source vintage identity and license fields are required")
    if not isinstance(redistribution_allowed, bool) or not isinstance(attribution_required, bool):
        raise TypeError("source license permissions must be explicit booleans")
    if not isinstance(vendor_first_available_attested, bool):
        raise TypeError("vendor first-availability attestation must be boolean")

    event = _utc(event_time, "event_time")
    published = _utc(source_published_at, "source_published_at", optional=True)
    available = _utc(first_available_at, "first_available_at", optional=True)
    ingested = _utc(ingested_at, "ingested_at")
    content_hash = _valid_hash(content_sha256, "content_sha256")
    terms_hash = _valid_hash(
        license_terms_sha256, "license_terms_sha256", optional=True
    )
    evidence_hash = _valid_hash(
        availability_evidence_sha256,
        "availability_evidence_sha256",
        optional=True,
    )

    if ingested < event:
        raise ValueError("local ingestion precedes observation event time")
    if published is not None and published < event:
        raise ValueError("source publication precedes observation event time")
    if published is not None and ingested < published:
        raise ValueError("local ingestion precedes source publication")
    if available is not None:
        if published is not None and available < published:
            raise ValueError("first availability precedes source publication")
        if available < event:
            raise ValueError("first availability precedes observation event time")
        if ingested < available:
            raise ValueError("local ingestion precedes first availability")
    if vendor_first_available_attested and (
        available is None or evidence_hash is None
    ):
        raise ValueError("attested first availability requires timestamp and evidence")
    if not vendor_first_available_attested and evidence_hash is not None:
        raise ValueError("unattested first availability cannot carry attestation evidence")

    provisional = SourceVintage(
        source_id=source_id.strip(),
        source_version=source_version.strip(),
        observation_id=observation_id.strip(),
        event_time=event,
        source_published_at=published,
        first_available_at=available,
        ingested_at=ingested,
        revision_id=revision_id.strip(),
        license_id=license_id.strip(),
        license_terms_sha256=terms_hash,
        redistribution_allowed=redistribution_allowed,
        attribution_required=attribution_required,
        content_sha256=content_hash,
        vendor_first_available_attested=vendor_first_available_attested,
        availability_evidence_sha256=evidence_hash,
        source_receipt_sha256="0" * 64,
    )
    return replace(
        provisional,
        source_receipt_sha256=_digest(_vintage_payload(provisional)),
    )


def verify_source_vintage(vintage: SourceVintage) -> None:
    if not isinstance(vintage, SourceVintage):
        raise TypeError("source vintage must be a SourceVintage receipt")
    rebuilt = make_source_vintage(
        source_id=vintage.source_id,
        source_version=vintage.source_version,
        observation_id=vintage.observation_id,
        event_time=vintage.event_time,
        source_published_at=vintage.source_published_at,
        first_available_at=vintage.first_available_at,
        ingested_at=vintage.ingested_at,
        revision_id=vintage.revision_id,
        license_id=vintage.license_id,
        license_terms_sha256=vintage.license_terms_sha256,
        redistribution_allowed=vintage.redistribution_allowed,
        attribution_required=vintage.attribution_required,
        content_sha256=vintage.content_sha256,
        vendor_first_available_attested=vintage.vendor_first_available_attested,
        availability_evidence_sha256=vintage.availability_evidence_sha256,
    )
    if vintage.source_receipt_sha256 != rebuilt.source_receipt_sha256:
        raise ValueError("source vintage receipt checksum mismatch")


def select_asof_vintage(
    vintages: Iterable[SourceVintage],
    *,
    observation_id: str,
    decision_asof: datetime | str,
    source_id: str | None = None,
    require_vendor_attestation: bool = True,
    allow_local_first_observed: bool = False,
) -> SourceUseReceipt:
    """Select the latest revision genuinely available at a decision cutoff.

    The default requires vendor first-availability attestation. Local
    first-observed time is a conservative fallback only when explicitly
    enabled and the data was ingested no later than the decision cutoff.
    """
    if not isinstance(observation_id, str) or not observation_id.strip():
        raise ValueError("point-in-time selection requires observation identity")
    if not isinstance(require_vendor_attestation, bool) or not isinstance(
        allow_local_first_observed, bool
    ):
        raise TypeError("point-in-time availability policy must be explicit")
    cutoff = _utc(decision_asof, "decision_asof")
    candidates = []
    for vintage in vintages:
        verify_source_vintage(vintage)
        if vintage.observation_id != observation_id:
            continue
        if source_id is not None and vintage.source_id != source_id:
            continue
        if (
            vintage.source_published_at is None
            or vintage.first_available_at is None
            or vintage.event_time > cutoff
            or vintage.source_published_at > cutoff
            or vintage.first_available_at > cutoff
        ):
            continue
        if require_vendor_attestation:
            if (
                not vintage.vendor_first_available_attested
                or vintage.availability_evidence_sha256 is None
                or vintage.source_version.lower() in _UNKNOWN
                or vintage.revision_id.lower() in _UNKNOWN
            ):
                continue
        elif not (
            vintage.vendor_first_available_attested
            or (
                allow_local_first_observed
                and vintage.ingested_at <= cutoff
            )
        ):
            continue
        candidates.append(vintage)

    if not candidates:
        raise ValueError(
            "no source vintage is verifiably available as-of the decision cutoff"
        )
    candidate_sources = {item.source_id for item in candidates}
    if source_id is None and len(candidate_sources) > 1:
        raise ValueError("source provider is ambiguous; explicit source_id is required")
    revision_receipts = {}
    for item in candidates:
        previous = revision_receipts.get(item.revision_id)
        if previous is not None and previous != item.source_receipt_sha256:
            raise ValueError("source revision identity has conflicting receipts")
        revision_receipts[item.revision_id] = item.source_receipt_sha256
    latest_time = max(item.first_available_at for item in candidates)
    latest = [item for item in candidates if item.first_available_at == latest_time]
    if len(latest) != 1:
        raise ValueError("ambiguous source vintage at latest availability timestamp")
    vintage = latest[0]
    availability_basis = (
        "vendor_attested"
        if vintage.vendor_first_available_attested
        else "local_first_observed"
    )
    use_hash = _digest(
        {
            "schema": "rfa/source-vintage-use/1",
            "source_receipt_sha256": vintage.source_receipt_sha256,
            "decision_asof": cutoff.isoformat(),
            "availability_basis": availability_basis,
        }
    )
    return SourceUseReceipt(vintage, cutoff, availability_basis, use_hash)


def verify_source_use_receipt(receipt: SourceUseReceipt) -> None:
    if not isinstance(receipt, SourceUseReceipt):
        raise TypeError("source use receipt must be a SourceUseReceipt")
    verify_source_vintage(receipt.vintage)
    cutoff = _utc(receipt.decision_asof, "decision_asof")
    vintage = receipt.vintage
    if (
        vintage.source_published_at is None
        or vintage.first_available_at is None
        or vintage.event_time > cutoff
        or vintage.source_published_at > cutoff
        or vintage.first_available_at > cutoff
    ):
        raise ValueError("source use receipt is outside its decision-time availability")
    expected_basis = (
        "vendor_attested"
        if vintage.vendor_first_available_attested
        else "local_first_observed"
    )
    if receipt.availability_basis != expected_basis:
        raise ValueError("source use receipt availability basis mismatch")
    if (
        receipt.availability_basis == "local_first_observed"
        and vintage.ingested_at > cutoff
    ):
        raise ValueError("local source was ingested after the decision cutoff")
    expected = _digest(
        {
            "schema": "rfa/source-vintage-use/1",
            "source_receipt_sha256": vintage.source_receipt_sha256,
            "decision_asof": cutoff.isoformat(),
            "availability_basis": receipt.availability_basis,
        }
    )
    if receipt.use_receipt_sha256 != expected:
        raise ValueError("source vintage use receipt checksum mismatch")


def require_redistributable(receipt: SourceUseReceipt) -> None:
    """Fail closed before exporting data without verified redistribution rights."""
    verify_source_use_receipt(receipt)
    vintage = receipt.vintage
    if (
        vintage.license_id.lower() in _UNKNOWN
        or not vintage.license_terms_sha256
        or not vintage.redistribution_allowed
    ):
        raise PermissionError("source license does not authorize redistribution")
