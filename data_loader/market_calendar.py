"""Explicit venue/session cutoff calendar for historical as-of replay.

Equity/Treasury/FX calendars must be supplied as versioned, source-stamped
session schedules. Missing holidays/early closes are *errors*, not silent
normal 16:00 sessions. CRYPTO_UTC is a dedicated 24/7 midnight-to-midnight
reference convention (not an exchange execution schedule).

This module does not license or attest calendar source truth.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from math import isfinite
from hashlib import sha256
import json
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


def _aware_utc(value: str | datetime) -> datetime:
    if isinstance(value, str):
        return _instant(value)
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError("venue clock requires timezone-aware as-of")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True, slots=True)
class ObservedClose:
    """Source-reported daily bar, NOT an executable fill or broker quote."""

    instrument: str
    session_date: str
    observed_at: str
    first_available_at: str
    price: float
    source_id: str


class VenueCalendar:
    """Immutable source-stamped venue timetable; nominal, not trade evidence."""

    def __init__(self, manifest: dict):
        if (not isinstance(manifest, dict)
                or manifest.get("schema") != "rfa/venue-calendar/1"
                or not isinstance(manifest.get("source"), str)
                or not manifest["source"].strip()
                or not isinstance(manifest.get("version"), str)
                or not manifest["version"].strip()):
            raise ValueError("invalid versioned venue calendar manifest")
        _instant(manifest["recorded_at"])
        instruments = manifest.get("instruments")
        if (not isinstance(instruments, dict) or not instruments
                or any(not isinstance(symbol, str) or not symbol
                       or symbol != symbol.strip()
                       or not isinstance(venue, str) or not venue
                       or venue != venue.strip()
                       for symbol, venue in instruments.items())):
            raise ValueError("venue calendar requires explicit instrument-to-venue mapping")
        if any(venue not in ALLOWED_VENUE_CALENDARS
               for venue in instruments.values()):
            raise ValueError("unsupported venue calendar; explicit policy registration required")
        rows = manifest.get("sessions")
        if not isinstance(rows, list):
            raise ValueError("venue calendar requires explicit sessions array")
        schedule = {}
        venue_zones = {}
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
                if venue in venue_zones and venue_zones[venue] != zone:
                    raise ValueError("venue timezone changed within one calendar snapshot")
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
        self.source_sha256 = sha256(json.dumps(
            self._raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    @classmethod
    def from_file(cls, path: str | Path) -> "VenueCalendar":
        """Consume only a bounded unchanged local calendar JSON source.

        The local byte snapshot is NOT independently witnessed original
        exchange publication or a grant of trading/market-data authority.
        """
        raw = read_regular_source(
            path, context="venue calendar JSON",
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
            raise ValueError("venue calendar JSON source must be an object")
        return cls(parsed)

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

    def venue_for(self, instrument: str) -> str:
        """No implicit 16:00 exchange close or equity alias for unknown assets."""
        try:
            return self._instruments[instrument]
        except (KeyError, TypeError) as exc:
            raise ValueError("unknown instrument; explicit venue mapping required") from exc

    def next_scheduled_close(
        self, instrument: str, signal_at: str | datetime,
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
            close = datetime.combine(session_day + timedelta(days=1),
                                     time.min, tzinfo=timezone.utc)
            return session_day, close
        zone = self._venue_zones[venue]
        signal_local_day = signal.astimezone(zone).date()
        open_days = sorted(day for v, day in self._schedule
                           if v == venue and day > signal_local_day
                           and self._schedule[v, day][1] == "open")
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
        candidate_day, scheduled_close = self.next_scheduled_close(
            instrument, signal)
        if not isinstance(observed, list):
            raise TypeError("observed bars must be a typed list")
        matched = [b for b in observed
                   if isinstance(b, ObservedClose)
                   and b.instrument == instrument
                   and b.session_date == candidate_day.isoformat()]
        if len(matched) != 1:
            raise ValueError("missing or duplicate source-observed next-session price")
        item = matched[0]
        if (isinstance(item.price, bool) or not isinstance(item.price, (int, float))
                or not isfinite(item.price) or item.price <= 0
                or not isinstance(item.source_id, str) or not item.source_id.strip()):
            raise ValueError("next-session source close missing price/provenance")
        observed_at = _instant(item.observed_at)
        first_available = _instant(item.first_available_at)
        if observed_at != scheduled_close:
            raise ValueError("observed bar event clock mismatches scheduled venue cutoff")
        if first_available < observed_at:
            raise ValueError("source price claims availability before its bar event")
        if first_available > query_at:
            raise ValueError("source quote not yet available as of historical replay")
        return item


def validate_observed_eod_panel(
    close: pd.DataFrame, venue_calendar, observed_bars,
) -> dict[pd.Timestamp, pd.Timestamp]:
    """Pin all price rows to as-known venue closes and source bar receipts.

    This is a local provenance contract, not independent vendor attestation
    or evidence that a bar could have been executed at its official close.
    Price-only synthetic research does not need this additional contract.
    """
    import numpy as np
    import pandas as pd

    if (not isinstance(close.index, pd.DatetimeIndex)
            or close.index.tz is None):
        raise ValueError("news folds require timezone-aware source EOD timestamps")
    if not isinstance(venue_calendar, VenueCalendar):
        raise ValueError("news folds require a versioned venue calendar")
    expected_count = len(close.index) * len(close.columns)
    if (not isinstance(observed_bars, (list, tuple))
            or len(observed_bars) != expected_count):
        raise ValueError("news folds require a complete source-stamped price panel")
    if venue_calendar._manifest_received_at > close.index[0].to_pydatetime():
        raise ValueError("venue calendar was not recorded before historical bars")

    bars = {}
    for bar in observed_bars:
        if (not isinstance(bar, ObservedClose)
                or not isinstance(bar.instrument, str)
                or not isinstance(bar.session_date, str)
                or not isinstance(bar.source_id, str)
                or not bar.source_id.strip()
                or type(bar.price) not in (int, float)
                or not np.isfinite(bar.price) or bar.price <= 0):
            raise ValueError("invalid source-stamped news research price receipt")
        key = (bar.instrument, bar.session_date)
        if key in bars:
            raise ValueError("duplicate source-stamped news research price receipt")
        bars[key] = bar

    session_cutoffs = {stamp: pd.Timestamp(stamp).tz_convert("UTC")
                       for stamp in close.index}
    for asset in close.columns:
        venue = venue_calendar.venue_for(asset)
        if venue == "CRYPTO_UTC":
            # Mixed 24/7 BTC and exchange-EOD fold timing is a separate
            # research protocol, not an implicit midnight=equity-close map.
            raise ValueError("news folds require an explicit non-crypto EOD protocol")
        zone = venue_calendar._venue_zones[venue]
        for timestamp, price in close[asset].items():
            cutoff = pd.Timestamp(timestamp).tz_convert("UTC")
            session_date = cutoff.tz_convert(zone).date().isoformat()
            scheduled = venue_calendar.close_at(
                session_date, venue=venue, decision_asof=cutoff.to_pydatetime())
            if pd.Timestamp(scheduled) != cutoff:
                raise ValueError("news fold timestamp differs from venue EOD close")
            bar = bars.get((asset, session_date))
            if bar is None:
                raise ValueError("missing source-stamped news research price receipt")
            try:
                observed = pd.Timestamp(bar.observed_at)
                available = pd.Timestamp(bar.first_available_at)
            except (TypeError, ValueError) as exc:
                raise ValueError("invalid observed price receipt timestamp") from exc
            if (pd.isna(observed) or pd.isna(available)
                    or observed.tzinfo is None or available.tzinfo is None
                    or observed.tz_convert("UTC") != cutoff
                    or not observed <= available
                    or available.tz_convert("UTC") > cutoff + pd.Timedelta(hours=12)
                    or float(bar.price) != float(price)):
                raise ValueError(
                    "news fold price/availability does not match as-of source")
            # News can be used only after the SLOWEST input bar is actually
            # available, not at an invented official 16:00 execution price.
            # Twelve hours is a conservative versioned US-EOD receipt budget,
            # entirely before the next regular US equity opening.
            session_cutoffs[timestamp] = max(
                session_cutoffs[timestamp], available.tz_convert("UTC"))
    return session_cutoffs
