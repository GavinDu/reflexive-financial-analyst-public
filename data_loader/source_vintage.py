"""Provider-neutral source vintage and point-in-time availability receipts.

Local ingestion timestamps are not vendor first-known attestations. Historical
point-in-time selection requires an externally attested availability time by
default; local first-observed timestamps are allowed only through an explicit
opt-in and only when ingestion preceded the decision cutoff.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from hashlib import sha256
from time import perf_counter

_HASH = re.compile(r"[0-9a-f]{64}")
_UNKNOWN = {"", "unknown", "unverified", "unversioned"}


def _utc(value: datetime | str | None, field: str, *, optional: bool = False):
    if value is None and optional:
        return None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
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
    ).encode()
    return sha256(raw).hexdigest()


def _vintage_payload(vintage: SourceVintage) -> dict:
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
    if redistribution_allowed and terms_hash is None:
        raise ValueError("redistribution requires a pinned license terms digest")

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
    """Verify a frozen receipt, reusing successful checks for identical values.

    SourceVintage is immutable and all of its fields are hashable. Caching the
    successful digest verification avoids re-hashing the same vintage for
    every daily decision cutoff while preserving fail-closed validation.
    """
    if not isinstance(vintage, SourceVintage):
        raise TypeError("source vintage must be a SourceVintage receipt")
    _verify_source_vintage_cached(vintage)


@lru_cache(maxsize=65536)
def _verify_source_vintage_cached(vintage: SourceVintage) -> None:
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
    matching_source_ids = set()
    for vintage in vintages:
        verify_source_vintage(vintage)
        if vintage.observation_id != observation_id:
            continue
        if source_id is not None and vintage.source_id != source_id:
            continue
        matching_source_ids.add(vintage.source_id)
        if (
            vintage.event_time > cutoff
            or vintage.ingested_at > cutoff
            or (
                vintage.source_published_at is not None
                and vintage.source_published_at > cutoff
            )
        ):
            continue
        if require_vendor_attestation:
            if (
                not vintage.vendor_first_available_attested
                or vintage.first_available_at is None
                or vintage.first_available_at > cutoff
                or vintage.availability_evidence_sha256 is None
                or vintage.source_version.lower() in _UNKNOWN
                or vintage.revision_id.lower() in _UNKNOWN
            ):
                continue
        elif vintage.vendor_first_available_attested:
            if (
                vintage.first_available_at is None
                or vintage.first_available_at > cutoff
                or vintage.availability_evidence_sha256 is None
                or vintage.source_version.lower() in _UNKNOWN
                or vintage.revision_id.lower() in _UNKNOWN
            ):
                continue
        elif not (
            allow_local_first_observed
            and vintage.ingested_at <= cutoff
            and vintage.source_version.lower() not in _UNKNOWN
            and vintage.revision_id.lower() not in _UNKNOWN
        ):
            continue
        candidates.append(vintage)

    if not candidates:
        raise ValueError(
            "no source vintage is verifiably available as-of the decision cutoff"
        )
    if source_id is None and len(matching_source_ids) > 1:
        raise ValueError("source provider is ambiguous; explicit source_id is required")
    revision_receipts = {}
    for item in candidates:
        previous = revision_receipts.get(item.revision_id)
        if previous is not None and previous != item.source_receipt_sha256:
            raise ValueError("source revision identity has conflicting receipts")
        revision_receipts[item.revision_id] = item.source_receipt_sha256
    latest_time = max(
        max(item.first_available_at, item.ingested_at)
        if item.vendor_first_available_attested
        else item.ingested_at
        for item in candidates
    )
    latest = [
        item for item in candidates
        if (
            max(item.first_available_at, item.ingested_at)
            if item.vendor_first_available_attested
            else item.ingested_at
        ) == latest_time
    ]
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
        vintage.event_time > cutoff
        or vintage.ingested_at > cutoff
        or (
            vintage.source_published_at is not None
            and vintage.source_published_at > cutoff
        )
    ):
        raise ValueError("source use receipt is outside its decision-time availability")
    expected_basis = (
        "vendor_attested"
        if vintage.vendor_first_available_attested
        else "local_first_observed"
    )
    if receipt.availability_basis != expected_basis:
        raise ValueError("source use receipt availability basis mismatch")
    if receipt.availability_basis == "vendor_attested":
        if (
            vintage.first_available_at is None
            or vintage.first_available_at > cutoff
            or vintage.availability_evidence_sha256 is None
            or vintage.source_version.lower() in _UNKNOWN
            or vintage.revision_id.lower() in _UNKNOWN
        ):
            raise ValueError(
                "vendor-attested source use requires known source version, revision and availability evidence"
            )
    elif (
        vintage.ingested_at > cutoff
        or vintage.source_version.lower() in _UNKNOWN
        or vintage.revision_id.lower() in _UNKNOWN
    ):
        raise ValueError(
            "local source use requires known source version and revision before the decision cutoff"
        )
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


def require_redistributable(
    receipt: SourceUseReceipt, *, attribution_provided: bool = False
) -> None:
    """Fail closed on redistribution rights and required attribution."""
    verify_source_use_receipt(receipt)
    if not isinstance(attribution_provided, bool):
        raise TypeError("attribution acknowledgement must be boolean")
    vintage = receipt.vintage
    if (
        vintage.license_id.lower() in _UNKNOWN
        or not vintage.license_terms_sha256
        or not vintage.redistribution_allowed
    ):
        raise PermissionError("source license does not authorize redistribution")
    if vintage.attribution_required and not attribution_provided:
        raise PermissionError("source license requires attribution before redistribution")


def _observation_content_sha256(instrument: str, event_time: datetime, value: float) -> str:
    return sha256(
        f"{instrument}|{event_time.isoformat()}|{value:.17g}".encode()
    ).hexdigest()


def make_synthetic_price_vintage_records(close) -> list[dict]:
    """Create deterministic per-instrument/session source receipts for fixtures."""
    if not hasattr(close, "iterrows") or not hasattr(close, "columns"):
        raise TypeError("synthetic price vintage input must be a DataFrame")
    terms_hash = sha256(b"RFA synthetic fixture; unrestricted redistribution").hexdigest()
    records = []
    for timestamp, row in close.iterrows():
        event_time = _utc(
            timestamp if getattr(timestamp, "tzinfo", None) else timestamp.replace(tzinfo=UTC),
            "event_time",
        )
        published = event_time + timedelta(minutes=5)
        available = published + timedelta(minutes=5)
        ingested = available + timedelta(minutes=5)
        for instrument, raw_value in row.items():
            instrument_id = str(instrument)
            if not instrument_id or "|" in instrument_id:
                raise ValueError(
                    "price instrument identity must be non-empty and cannot contain "
                    "the observation delimiter"
                )
            value = float(raw_value)
            if not math.isfinite(value):
                continue
            records.append(
                {
                    "source_id": "synthetic_fixture",
                    "source_version": "synthetic-v1",
                    "observation_id": f"{instrument_id}|{event_time.isoformat()}",
                    "event_time": event_time,
                    "source_published_at": published,
                    "first_available_at": available,
                    "ingested_at": ingested,
                    "revision_id": f"synthetic-r1-{event_time:%Y%m%d}",
                    "license_id": "RFA-SYNTHETIC-1",
                    "license_terms_sha256": terms_hash,
                    "redistribution_allowed": True,
                    "attribution_required": False,
                    "content_sha256": _observation_content_sha256(
                        instrument_id, event_time, value
                    ),
                    "vendor_first_available_attested": False,
                    "availability_evidence_sha256": None,
                    "value": value,
                    "instrument": str(instrument),
                }
            )
    return records


def validate_price_vintage_panel(
    close,
    vintage_records: Iterable[dict],
    *,
    decision_asof_index,
    source_id: str | None = None,
    allow_unattested_synthetic: bool = False,
) -> list[SourceUseReceipt]:
    """Require one content-matching source vintage for every price observation."""
    if not hasattr(close, "iterrows") or not hasattr(close, "columns"):
        raise TypeError("price vintage validation requires a DataFrame")
    profile_enabled = os.getenv("RFA_E2E_PROFILE") == "1"
    profile_clock = perf_counter()

    def profile_mark(phase: str, *, progress: str | None = None) -> None:
        nonlocal profile_clock
        if profile_enabled:
            now = perf_counter()
            suffix = f" {progress}" if progress else ""
            print(
                f"RFA_PROFILE phase={phase} elapsed_seconds={now - profile_clock:.3f}{suffix}",
                file=sys.stderr,
                flush=True,
            )
            profile_clock = now

    records_by_observation: dict[str, list[SourceVintage]] = {}
    values_by_receipt: dict[str, float] = {}
    for record in vintage_records:
        if "value" not in record or "instrument" not in record:
            raise ValueError("price vintage record requires instrument and value")
        instrument_id = record["instrument"]
        if (
            not isinstance(instrument_id, str)
            or not instrument_id.strip()
            or "|" in instrument_id
        ):
            raise ValueError("price vintage instrument identity is invalid")
        event_time = _utc(record["event_time"], "event_time")
        expected_observation_id = f"{instrument_id}|{event_time.isoformat()}"
        if record["observation_id"] != expected_observation_id:
            raise ValueError(
                "price vintage observation identity does not match "
                "instrument and event time"
            )
        vintage = make_source_vintage(
            source_id=record["source_id"],
            source_version=record["source_version"],
            observation_id=record["observation_id"],
            event_time=event_time,
            source_published_at=record["source_published_at"],
            first_available_at=record["first_available_at"],
            ingested_at=record["ingested_at"],
            revision_id=record["revision_id"],
            license_id=record["license_id"],
            license_terms_sha256=record["license_terms_sha256"],
            redistribution_allowed=record["redistribution_allowed"],
            attribution_required=record["attribution_required"],
            content_sha256=record["content_sha256"],
            vendor_first_available_attested=record["vendor_first_available_attested"],
            availability_evidence_sha256=record["availability_evidence_sha256"],
        )
        if allow_unattested_synthetic and not vintage.source_id.startswith("synthetic"):
            raise ValueError("unattested local availability is restricted to synthetic fixtures")
        records_by_observation.setdefault(vintage.observation_id, []).append(vintage)
        values_by_receipt[vintage.source_receipt_sha256] = float(record["value"])

    profile_mark(
        "price_vintage_record_indexing",
        progress=f"records={sum(len(items) for items in records_by_observation.values())}",
    )
    price_index = list(close.index)
    decisions = list(decision_asof_index)
    if len(price_index) != len(decisions):
        raise ValueError("price decision-as-of index must match observations")
    close_values = close.to_numpy(dtype=float, copy=False)
    instrument_ids = [str(instrument) for instrument in close.columns]
    uses = []
    profile_mark("price_vintage_selection_start")
    for position, (timestamp, decision) in enumerate(zip(price_index, decisions, strict=True)):
        if not allow_unattested_synthetic and (
            getattr(timestamp, "tzinfo", None) is None
            or getattr(decision, "tzinfo", None) is None
        ):
            raise ValueError("point-in-time price timestamps must be timezone-aware")
        event_time = _utc(
            timestamp if getattr(timestamp, "tzinfo", None) else timestamp.replace(tzinfo=UTC),
            "event_time",
        )
        cutoff = _utc(
            decision if getattr(decision, "tzinfo", None) else decision.replace(tzinfo=UTC),
            "decision_asof",
        )
        for instrument_position, instrument_id in enumerate(instrument_ids):
            observation_id = f"{instrument_id}|{event_time.isoformat()}"
            candidates = records_by_observation.get(observation_id)
            if not candidates:
                raise ValueError(f"price observation lacks source vintage: {observation_id}")
            use = select_asof_vintage(
                candidates,
                observation_id=observation_id,
                decision_asof=cutoff,
                source_id=source_id,
                require_vendor_attestation=not allow_unattested_synthetic,
                allow_local_first_observed=allow_unattested_synthetic,
            )
            value = float(close_values[position, instrument_position])
            receipt_value = values_by_receipt[use.vintage.source_receipt_sha256]
            if value != receipt_value:
                raise ValueError("price panel value differs from its source vintage receipt")
            expected_content = _observation_content_sha256(
                instrument_id, event_time, value
            )
            if use.vintage.content_sha256 != expected_content:
                raise ValueError("price observation content hash does not match panel value")
            uses.append(use)
        if profile_enabled and (position + 1) % 250 == 0:
            profile_mark(
                "price_vintage_selection_progress",
                progress=f"rows={position + 1}/{len(price_index)} uses={len(uses)}",
            )
    profile_mark("price_vintage_validation_complete", progress=f"uses={len(uses)}")
    return uses

def source_use_receipt_to_record(receipt: SourceUseReceipt) -> dict:
    """Return a complete JSON-safe immutable source-use receipt record."""
    verify_source_use_receipt(receipt)
    vintage = receipt.vintage
    vintage_record = _vintage_payload(vintage)
    vintage_record["source_receipt_sha256"] = vintage.source_receipt_sha256
    return {
        "schema": "rfa/source-use-receipt-record/1",
        "vintage": vintage_record,
        "decision_asof": receipt.decision_asof.isoformat(),
        "availability_basis": receipt.availability_basis,
        "use_receipt_sha256": receipt.use_receipt_sha256,
    }


def source_use_receipt_from_record(record: dict) -> SourceUseReceipt:
    """Rehydrate and verify a persisted source-use receipt record."""
    if not isinstance(record, dict) or record.get("schema") != "rfa/source-use-receipt-record/1":
        raise ValueError("unsupported source-use receipt record schema")
    vintage_record = record.get("vintage")
    if not isinstance(vintage_record, dict):
        raise TypeError("source-use receipt record vintage must be a mapping")
    vintage = make_source_vintage(
        source_id=vintage_record.get("source_id"),
        source_version=vintage_record.get("source_version"),
        observation_id=vintage_record.get("observation_id"),
        event_time=vintage_record.get("event_time"),
        source_published_at=vintage_record.get("source_published_at"),
        first_available_at=vintage_record.get("first_available_at"),
        ingested_at=vintage_record.get("ingested_at"),
        revision_id=vintage_record.get("revision_id"),
        license_id=vintage_record.get("license_id"),
        license_terms_sha256=vintage_record.get("license_terms_sha256"),
        redistribution_allowed=vintage_record.get("redistribution_allowed"),
        attribution_required=vintage_record.get("attribution_required"),
        content_sha256=vintage_record.get("content_sha256"),
        vendor_first_available_attested=vintage_record.get("vendor_first_available_attested"),
        availability_evidence_sha256=vintage_record.get("availability_evidence_sha256"),
    )
    if vintage_record.get("source_receipt_sha256") != vintage.source_receipt_sha256:
        raise ValueError("persisted source vintage receipt checksum mismatch")
    receipt = SourceUseReceipt(
        vintage=vintage,
        decision_asof=_utc(record.get("decision_asof"), "decision_asof"),
        availability_basis=record.get("availability_basis"),
        use_receipt_sha256=record.get("use_receipt_sha256"),
    )
    verify_source_use_receipt(receipt)
    return receipt
