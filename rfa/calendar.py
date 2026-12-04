"""Strict read-only venue cutoff report: one Python/CLI contract.

No broker connection, portfolio order, market price fabrication, approval or
risk-policy mutation is possible through this interface.
"""
from __future__ import annotations

from pathlib import Path

from data_loader.market_calendar import VenueCalendar


_SCHEMA = "rfa/1"
_ALLOWED_INPUT_KEYS = frozenset({"schema", "asof"})


def apply(doc: dict, *, calendar_path: str | Path, venue: str,
          session_date: str) -> dict:
    """Return a canonical source-stamped research report, never an order."""
    if not isinstance(doc, dict):
        raise TypeError("calendar input must be a versioned JSON object")
    unknown = set(doc) - _ALLOWED_INPUT_KEYS
    if unknown:
        raise ValueError("calendar input contains unsupported or authorization-like fields")
    if doc.get("schema") != _SCHEMA:
        raise ValueError("calendar input requires schema rfa/1")
    asof = doc.get("asof")
    if not isinstance(asof, str) or not asof.strip():
        raise ValueError("calendar input requires explicit decision asof")
    if not isinstance(venue, str) or not venue.strip():
        raise ValueError("calendar input requires explicit venue")
    if not isinstance(session_date, str) or not session_date.strip():
        raise ValueError("calendar input requires explicit session date")
    calendar = VenueCalendar.from_file(calendar_path)
    close = calendar.close_at(session_date, venue=venue,
                              decision_asof=asof)
    return {
        "schema": _SCHEMA,
        "asof": asof,
        "calendar": {
            "schema": "rfa/venue-calendar-report/1",
            "status": "source_stamped_reference_only",
            "venue": venue,
            "session_date": session_date,
            "close_at_utc": close.isoformat(),
            "calendar_sha256": calendar.source_sha256,
            "upstream_calendar_attested": False,
            "promotion_authorized": False,
            "broker_execution_allowed": False,
        },
    }
