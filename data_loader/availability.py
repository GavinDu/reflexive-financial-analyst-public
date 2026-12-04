"""Strict availability cutoffs for heterogeneous PIT source observations.

Reject unknown/missing timestamps; do not infer a universal market close.
This is a validator, not an exchange-calendar or vendor-attestation service.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def _utc(value: Any) -> datetime:
    if not isinstance(value, str):
        raise ValueError("timestamp must be an offset-aware ISO string")
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("timestamp must include UTC offset")
    return dt.astimezone(timezone.utc)


def verify_observation_availability(
    record: dict[str, Any], *, decision_at: str,
    max_age_seconds: int | None = None,
) -> dict[str, Any]:
    """Validate the earliest defensible local availability of an observation.

    Source publication alone never proves ingestion or availability.
    Every timestamp must be present, offset-aware and internally consistent.
    """
    if not isinstance(record, dict):
        raise ValueError("observation must be a mapping")
    required = ("event_time", "source_published_at", "first_available_at",
                "ingested_at", "source_id", "revision_id", "schema_version",
                "content_sha256")
    if any(k not in record for k in required):
        raise ValueError("missing PIT observation contract field")
    for key in ("source_id", "revision_id", "schema_version"):
        if not isinstance(record[key], str) or not record[key].strip():
            raise ValueError("invalid PIT observation identity")
    digest = record["content_sha256"]
    if (not isinstance(digest, str) or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)):
        raise ValueError("invalid PIT content digest")
    event = _utc(record["event_time"])
    published = _utc(record["source_published_at"])
    available = _utc(record["first_available_at"])
    ingested = _utc(record["ingested_at"])
    cutoff = _utc(decision_at)
    if event > published or published > available or available > ingested:
        raise ValueError("inconsistent PIT event/publication/availability/ingestion")
    if ingested > cutoff:
        raise ValueError("observation not locally known at decision cutoff")
    if max_age_seconds is not None:
        if (not isinstance(max_age_seconds, int) or isinstance(max_age_seconds, bool)
                or max_age_seconds < 0):
            raise ValueError("invalid PIT maximum age")
        if (cutoff - ingested).total_seconds() > max_age_seconds:
            raise ValueError("stale PIT observation")
    return {"available_asof": cutoff.isoformat(),
            "source_id": record["source_id"],
            "revision_id": record["revision_id"],
            "content_sha256": digest}
