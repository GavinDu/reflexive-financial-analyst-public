"""Explicit venue/session cutoff calendar for historical as-of replay.

Equity/Treasury/FX calendars must be supplied as versioned, source-stamped
session schedules. Missing holidays/early closes are *errors*, not silent
normal 16:00 sessions. CRYPTO_UTC is a dedicated 24/7 midnight-to-midnight
reference convention (not an exchange execution schedule).

This module does not license or attest calendar source truth.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def _instant(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("calendar data timestamp must contain UTC offset")
    return dt.astimezone(timezone.utc)


def _time(value: str, day: date, zone: ZoneInfo) -> datetime:
    naive = datetime.combine(day, time.fromisoformat(value))
    before = naive.replace(tzinfo=zone, fold=0)
    after = naive.replace(tzinfo=zone, fold=1)
    if before.utcoffset() != after.utcoffset():
        raise ValueError("ambiguous venue local clock around DST transition")
    if before.astimezone(timezone.utc).astimezone(zone).replace(tzinfo=None) != naive:
        raise ValueError("nonexistent venue local clock around DST transition")
    return before.astimezone(timezone.utc)


class VenueCalendar:
    """An immutable in-memory source-stamped calendar snapshot."""

    def __init__(self, manifest: dict):
        if (not isinstance(manifest, dict)
                or manifest.get("schema") != "rfa/venue-calendar/1"
                or not isinstance(manifest.get("source"), str)
                or not manifest["source"].strip()
                or not isinstance(manifest.get("version"), str)
                or not manifest["version"].strip()):
            raise ValueError("invalid versioned venue calendar manifest")
        _instant(manifest["recorded_at"])
        rows = manifest.get("sessions")
        if not isinstance(rows, list):
            raise ValueError("venue calendar requires explicit sessions array")
        schedule = {}
        for row in rows:
            venue = row["venue"]
            if venue == "CRYPTO_UTC" or not isinstance(venue, str) or not venue:
                raise ValueError("CRYPTO_UTC convention cannot override venue sessions")
            day = date.fromisoformat(row["date"])
            key = (venue, day)
            if key in schedule:
                raise ValueError("duplicate venue/session date")
            recorded = _instant(row["recorded_at"])
            if recorded < _instant(manifest["recorded_at"]):
                raise ValueError("venue calendar session predates declared source receipt")
            status = row["status"]
            if status not in ("open", "closed"):
                raise ValueError("invalid trading session status")
            opening, closing = None, None
            if status == "open":
                try:
                    zone = ZoneInfo(row["timezone"])
                except (ZoneInfoNotFoundError, KeyError) as exc:
                    raise ValueError("unknown venue timezone") from exc
                opening = _time(row["opens_local"], day, zone)
                closing = _time(row["closes_local"], day, zone)
                if not opening < closing:
                    raise ValueError("venue open/close timestamps are inconsistent")
            schedule[key] = (recorded, status, opening, closing)
        self._raw = json.loads(json.dumps(manifest, sort_keys=True))
        self._schedule = schedule
        self.source_sha256 = sha256(json.dumps(
            self._raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    @classmethod
    def from_file(cls, path: str | Path) -> "VenueCalendar":
        return cls(json.loads(Path(path).read_text()))

    def close_at(self, day: date | str, *, venue: str,
                 decision_asof: str | datetime) -> datetime:
        when = date.fromisoformat(day) if isinstance(day, str) else day
        if isinstance(decision_asof, str):
            at = _instant(decision_asof)
        elif (isinstance(decision_asof, datetime)
              and decision_asof.tzinfo is not None):
            at = decision_asof.astimezone(timezone.utc)
        else:
            raise ValueError("calendar decision_asof needs explicit timezone")
        if venue == "CRYPTO_UTC":
            # A UTC daily bar dated D ends at midnight D+1.
            close = datetime.combine(when + timedelta(days=1),
                                     time.min, tzinfo=timezone.utc)
        else:
            row = self._schedule.get((venue, when))
            if row is None:
                raise ValueError("missing venue session: do not invent 16:00 close")
            recorded, status, _, close = row
            if recorded > at:
                raise ValueError("venue session was not recorded by decision time")
            if status == "closed":
                raise ValueError("market closed on the requested session date")
        if close > at:
            raise ValueError("session close was not yet observable as of decision")
        return close

    def observed_at(self, day: date | str, *, venue: str) -> datetime:
        """Strict historical feature cutoff; calendar must predate the close."""
        when = date.fromisoformat(day) if isinstance(day, str) else day
        if venue == "CRYPTO_UTC":
            close = datetime.combine(when + timedelta(days=1),
                                     time.min, tzinfo=timezone.utc)
        else:
            row = self._schedule.get((venue, when))
            if row is None or row[1] != "open":
                raise ValueError("no open venue session on the requested day")
            close = row[3]
        return self.close_at(when, venue=venue, decision_asof=close)
