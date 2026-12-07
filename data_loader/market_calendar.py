"""Explicit venue/session cutoff calendar for historical as-of replay.

Equity/Treasury/FX calendars must be supplied as versioned, source-stamped
session schedules. Missing holidays/early closes are *errors*, not silent
normal 16:00 sessions. CRYPTO_UTC is a dedicated 24/7 midnight-to-midnight
reference convention (not an exchange execution schedule).

This module does not license or attest calendar source truth.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from hashlib import sha256
from math import isfinite
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from rfa.source_files import read_regular_source

MAX_CALENDAR_SOURCE_BYTES = 8 * 1024 * 1024


def _unique_calendar_keys(pairs: list[tuple[str, object]]) -> dict:
    """Reject ambiguous duplicate market/session/availability metadata."""
    result: dict = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("duplicate venue calendar JSON key: " + name)
        result[name] = value
    return result


def _invalid_calendar_constant(value: str):
    raise ValueError("nonfinite venue calendar JSON constant: " + value)


# Explicitly supported schedule conventions; no unrecognized exchange alias.
# XNYS/ARCX/XNAS share US-equity venue schedule *formats*, not a promise
# that every ETF uses the same listing venue, price source or liquidity.
ALLOWED_VENUE_CALENDARS = frozenset({"XNYS", "XNAS", "ARCX", "CRYPTO_UTC"})


def _instant(value: str) -> datetime:
    if not isinstance(value, str):
        raise TypeError("calendar timestamp must be a string")
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError("calendar data timestamp must contain UTC offset")
    return dt.astimezone(UTC)


def _time(value: str, day: date, zone: ZoneInfo) -> datetime:
    naive = datetime.combine(day, time.fromisoformat(value))
    before = naive.replace(tzinfo=zone, fold=0)
    after = naive.replace(tzinfo=zone, fold=1)
    if before.utcoffset() != after.utcoffset():
        raise ValueError("ambiguous venue local clock around DST transition")
    if before.astimezone(UTC).astimezone(zone).replace(tzinfo=None) != naive:
        raise ValueError("nonexistent venue local clock around DST transition")
    return before.astimezone(UTC)


def _aware_utc(value: str | datetime) -> datetime:
    if isinstance(value, str):
        return _instant(value)
    if not isinstance(value, datetime):
        raise TypeError("venue clock must be a datetime or timestamp string")
    if value.tzinfo is None:
        raise ValueError("venue clock requires timezone-aware as-of")
    return value.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class ObservedClose:
    """Source-reported daily bar, NOT an executable fill or broker quote."""

    instrument: str
    session_date: str
    observed_at: str
    first_available_at: str | None
    price: float
    source_id: str
    source_version: str = "unknown"
    source_published_at: str | None = None
    ingested_at: str | None = None
    revision_id: str = "unversioned"
    license_id: str = "unknown"
    license_terms_sha256: str | None = None
    redistribution_allowed: bool = False
    attribution_required: bool = True
    content_sha256: str | None = None
    vendor_first_available_attested: bool = False
    availability_evidence_sha256: str | None = None

    def __post_init__(self):
        if any(
            not isinstance(value, str) or not value.strip()
            for value in (
                self.instrument,
                self.session_date,
                self.source_id,
                self.source_version,
                self.revision_id,
                self.license_id,
            )
        ):
            raise ValueError("observed close requires instrument, session, source and license identity")
        if not isinstance(self.vendor_first_available_attested, bool):
            raise TypeError("vendor first-availability attestation must be boolean")
        if not isinstance(self.redistribution_allowed, bool) or not isinstance(
            self.attribution_required, bool
        ):
            raise TypeError("observed close license permissions must be explicit booleans")
        event_time = _instant(self.observed_at)
        first_available = (
            _instant(self.first_available_at)
            if self.first_available_at is not None
            else None
        )
        if first_available is not None and first_available < event_time:
            raise ValueError("source price claims availability before its bar event")
        if self.source_published_at is not None:
            published = _instant(self.source_published_at)
            if published < event_time:
                raise ValueError("source publication precedes observed bar event")
        else:
            published = None
        if self.ingested_at is not None:
            ingested = _instant(self.ingested_at)
            if ingested < event_time:
                raise ValueError("local ingestion precedes its bar event")
            if first_available is not None and ingested < first_available:
                raise ValueError("local ingestion precedes source first availability")
        if self.vendor_first_available_attested:
            if (
                first_available is None
                or published is None
                or self.ingested_at is None
                or self.source_version.lower() in {"", "unknown"}
                or self.revision_id.lower() in {"", "unversioned"}
                or self.availability_evidence_sha256 is None
                or self.content_sha256 is None
            ):
                raise ValueError("attested observed close requires complete source-vintage evidence")
        elif self.availability_evidence_sha256 is not None:
            raise ValueError("unattested observed close cannot carry availability evidence")
        for name, digest in (
            ("license_terms_sha256", self.license_terms_sha256),
            ("content_sha256", self.content_sha256),
            ("availability_evidence_sha256", self.availability_evidence_sha256),
        ):
            if digest is not None and (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
            ):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")
        if self.redistribution_allowed and self.license_terms_sha256 is None:
            raise ValueError("observed close redistribution requires pinned license terms")

    def to_source_vintage(self):
        """Convert this bar to the shared immutable source-vintage contract."""
        from data_loader.source_vintage import make_source_vintage

        if self.ingested_at is None or self.content_sha256 is None:
            raise ValueError("observed close lacks local ingestion/content receipt")
        return make_source_vintage(
            source_id=self.source_id,
            source_version=self.source_version,
            observation_id=f"{self.instrument}|{self.session_date}",
            event_time=self.observed_at,
            source_published_at=self.source_published_at,
            first_available_at=self.first_available_at,
            ingested_at=self.ingested_at,
            revision_id=self.revision_id,
            license_id=self.license_id,
            license_terms_sha256=self.license_terms_sha256,
            redistribution_allowed=self.redistribution_allowed,
            attribution_required=self.attribution_required,
            content_sha256=self.content_sha256,
            vendor_first_available_attested=self.vendor_first_available_attested,
            availability_evidence_sha256=self.availability_evidence_sha256,
        )


class VenueCalendar:
    """Immutable source-stamped venue timetable; nominal, not trade evidence."""

    def __init__(self, manifest: dict):
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema") != "rfa/venue-calendar/1"
            or not isinstance(manifest.get("source"), str)
            or not manifest["source"].strip()
            or not isinstance(manifest.get("version"), str)
            or not manifest["version"].strip()
        ):
            raise ValueError("invalid versioned venue calendar manifest")
        _instant(manifest["recorded_at"])
        instruments = manifest.get("instruments")
        if (
            not isinstance(instruments, dict)
            or not instruments
            or any(
                not isinstance(symbol, str)
                or not symbol
                or symbol != symbol.strip()
                or not isinstance(venue, str)
                or not venue
                or venue != venue.strip()
                for symbol, venue in instruments.items()
            )
        ):
            raise ValueError(
                "venue calendar requires explicit instrument-to-venue mapping"
            )
        if any(venue not in ALLOWED_VENUE_CALENDARS for venue in instruments.values()):
            raise ValueError(
                "unsupported venue calendar; explicit policy registration required"
            )
        rows = manifest.get("sessions")
        if not isinstance(rows, list):
            raise TypeError("venue calendar sessions must be an array")
        schedule = {}
        venue_zones = {}
        for row in rows:
            venue = row["venue"]
            if not isinstance(venue, str) or not venue:
                raise TypeError("venue session identifier must be a nonblank string")
            if venue == "CRYPTO_UTC":
                raise ValueError("CRYPTO_UTC convention cannot override venue sessions")
            day = date.fromisoformat(row["date"])
            key = (venue, day)
            if key in schedule:
                raise ValueError("duplicate venue/session date")
            recorded = _instant(row["recorded_at"])
            if recorded < _instant(manifest["recorded_at"]):
                raise ValueError(
                    "venue calendar session predates declared source receipt"
                )
            status = row["status"]
            if status not in ("open", "closed"):
                raise ValueError("invalid trading session status")
            opening, closing = None, None
            if status == "open":
                try:
                    zone = ZoneInfo(row["timezone"])
                except (ZoneInfoNotFoundError, KeyError) as exc:
                    raise ValueError("unknown venue timezone") from exc
                if venue in venue_zones and venue_zones[venue] != zone:
                    raise ValueError(
                        "venue timezone changed within one calendar snapshot"
                    )
                venue_zones[venue] = zone
                opening = _time(row["opens_local"], day, zone)
                closing = _time(row["closes_local"], day, zone)
                if not opening < closing:
                    raise ValueError("venue open/close timestamps are inconsistent")
            schedule[key] = (recorded, status, opening, closing)
        for venue in instruments.values():
            if venue != "CRYPTO_UTC" and venue not in venue_zones:
                raise ValueError("registered instrument has no open venue schedule")
        self._raw = json.loads(json.dumps(manifest, sort_keys=True))
        self._instruments = dict(instruments)
        self._venue_zones = venue_zones
        self._schedule = schedule
        self._manifest_received_at = _instant(manifest["recorded_at"])
        self.source_sha256 = sha256(
            json.dumps(self._raw, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    @classmethod
    def from_file(cls, path: str | Path) -> VenueCalendar:
        """Consume only a bounded unchanged local calendar JSON source.

        The local byte snapshot is NOT independently witnessed original
        exchange publication or a grant of trading/market-data authority.
        """
        raw = read_regular_source(
            path,
            context="venue calendar JSON",
            max_bytes=MAX_CALENDAR_SOURCE_BYTES,
        )
        try:
            parsed = json.loads(
                raw.decode("utf-8"),
                object_pairs_hook=_unique_calendar_keys,
                parse_constant=_invalid_calendar_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid venue calendar JSON source") from exc
        if not isinstance(parsed, dict):
            raise TypeError("venue calendar JSON source must be an object")
        return cls(parsed)

    def close_at(
        self, day: date | str, *, venue: str, decision_asof: str | datetime
    ) -> datetime:
        when = date.fromisoformat(day) if isinstance(day, str) else day
        if isinstance(decision_asof, str):
            at = _instant(decision_asof)
        elif isinstance(decision_asof, datetime) and decision_asof.tzinfo is not None:
            at = decision_asof.astimezone(UTC)
        else:
            raise ValueError("calendar decision_asof needs explicit timezone")
        if venue == "CRYPTO_UTC":
            # A UTC daily bar dated D ends at midnight D+1.
            close = datetime.combine(when + timedelta(days=1), time.min, tzinfo=UTC)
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
            close = datetime.combine(when + timedelta(days=1), time.min, tzinfo=UTC)
        else:
            row = self._schedule.get((venue, when))
            if row is None or row[1] != "open":
                raise ValueError("no open venue session on the requested day")
            close = row[3]
        return self.close_at(when, venue=venue, decision_asof=close)

    def venue_for(self, instrument: str) -> str:
        """No implicit 16:00 exchange close or equity alias for unknown assets."""
        try:
            return self._instruments[instrument]
        except (KeyError, TypeError) as exc:
            raise ValueError(
                "unknown instrument; explicit venue mapping required"
            ) from exc

    def next_scheduled_close(
        self,
        instrument: str,
        signal_at: str | datetime,
    ) -> tuple[date, datetime]:
        """Return nominal next EOD bar clock, not a fill or observed quote.

        Exchange EOD decisions never act on their own date. For an equity
        venue, all weekdays between the decision-local day and the next
        open session MUST be explicitly scheduled (including holidays).
        Calendar receipt must predate the signal: no retrospective rewrites.
        Crypto's UTC daily convention is separately documented and does
        not represent uninterrupted executable liquidity.
        """
        signal = _aware_utc(signal_at)
        venue = self.venue_for(instrument)
        if self._manifest_received_at > signal:
            raise ValueError("venue calendar was not known at signal time")
        if venue == "CRYPTO_UTC":
            session_day = signal.date()
            close = datetime.combine(
                session_day + timedelta(days=1), time.min, tzinfo=UTC
            )
            return session_day, close
        zone = self._venue_zones[venue]
        signal_local_day = signal.astimezone(zone).date()
        open_days = sorted(
            day
            for v, day in self._schedule
            if v == venue
            and day > signal_local_day
            and self._schedule[v, day][1] == "open"
        )
        if not open_days:
            raise ValueError("no source-stamped next trading session")
        candidate = open_days[0]
        cursor = signal_local_day + timedelta(days=1)
        while cursor <= candidate:
            record = self._schedule.get((venue, cursor))
            if record is None:
                if cursor.weekday() < 5:
                    raise ValueError("unrecorded weekday/holiday in venue calendar")
            elif record[0] > signal:
                raise ValueError("venue schedule revision was not known at signal time")
            cursor += timedelta(days=1)
        return candidate, self._schedule[venue, candidate][3]

    def next_observed_close(
        self,
        instrument: str,
        signal_at: str | datetime,
        observed: list[ObservedClose],
        *,
        asof: str | datetime,
        require_vendor_attestation: bool = True,
    ) -> ObservedClose:
        """Require a genuine recorded bar for the *first* eligible session.

        A venue calendar alone NEVER produces an executable price. A missing
        next bar, late-received bar, synthetic forward-fill or duplicate
        source row must fail rather than moving the test to a profitable
        later date. This verifies research observation times, not custody,
        broker execution or a guarantee that a market order can fill.
        """
        signal = _aware_utc(signal_at)
        query_at = _aware_utc(asof)
        if query_at < signal:
            raise ValueError("as-of time precedes decision signal")
        candidate_day, scheduled_close = self.next_scheduled_close(instrument, signal)
        if not isinstance(observed, list):
            raise TypeError("observed bars must be a typed list")
        matched = [
            b
            for b in observed
            if isinstance(b, ObservedClose)
            and b.instrument == instrument
            and b.session_date == candidate_day.isoformat()
        ]
        if len(matched) != 1:
            raise ValueError("missing or duplicate source-observed next-session price")
        item = matched[0]
        if (
            isinstance(item.price, bool)
            or not isinstance(item.price, (int, float))
            or not isfinite(item.price)
            or item.price <= 0
            or not isinstance(item.source_id, str)
            or not item.source_id.strip()
        ):
            raise ValueError("next-session source close missing price/provenance")
        observed_at = _instant(item.observed_at)
        if observed_at != scheduled_close:
            raise ValueError(
                "observed bar event clock mismatches scheduled venue cutoff"
            )
        if not isinstance(require_vendor_attestation, bool):
            raise TypeError("vendor first-availability requirement must be boolean")
        if require_vendor_attestation:
            if not item.vendor_first_available_attested:
                raise ValueError("observed close lacks vendor first-availability attestation")
            first_available = _instant(item.first_available_at)
            if first_available > query_at:
                raise ValueError("source quote not yet available as of historical replay")
            item.to_source_vintage()
        else:
            if item.vendor_first_available_attested:
                first_available = _instant(item.first_available_at)
                if first_available > query_at:
                    raise ValueError("source quote not yet available as of historical replay")
            else:
                if item.ingested_at is None:
                    raise ValueError("local observed close lacks an ingestion receipt")
                if _instant(item.ingested_at) > query_at:
                    raise ValueError("source quote not yet available as of historical replay")
            item.to_source_vintage()
        return item
