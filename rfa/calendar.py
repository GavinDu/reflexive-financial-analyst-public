"""Strict read-only venue calendar as-of query for RFA reports."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from data_loader.market_calendar import VenueCalendar


def apply(doc: dict, *, calendar_path: str | Path, venue: str,
          session_date: str) -> dict:
    if not doc.get("asof"):
        raise ValueError("calendar query requires decision asof")
    venue_calendar = VenueCalendar.from_file(calendar_path)
    close = venue_calendar.close_at(
        session_date, venue=venue, decision_asof=doc["asof"])
    result = deepcopy(doc)
    result["calendar"] = {
        "status": "source_stamped_reference_only",
        "venue": venue, "session_date": session_date,
        "close_at_utc": close.isoformat(),
        "calendar_sha256": venue_calendar.source_sha256,
        "upstream_calendar_attested": False,
        "promotion_authorized": False,
        "broker_execution_allowed": False,
    }
    return result
