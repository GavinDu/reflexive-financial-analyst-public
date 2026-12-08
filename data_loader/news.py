"""Decoupled news store: the contract between the news-fetching agent and the core analyst.

Ownership split (enforced by convention, documented in NEWS_AGENT_CONTRACT.md):
  * The NEWS AGENT owns fetching + extraction and WRITES here. It never
    touches evaluation, backtest, or reporting code.
  * The CORE ANALYST (factors, state, daily briefing, research) only READS.
    It never fetches news, calls news APIs, or scrapes.

The SQLite DB is the only channel between the two. Schema changes go
through the NewsEvent Pydantic model below -- the agent validates against
it before writing, the core trusts what validates.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path

import pandas as pd
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from data_loader.receipts import receipt_sha256

DEFAULT_NEWS_DB = Path("news/news.sqlite3")


def default_db_path() -> Path:
    """DB location; override with the NEWS_DB_PATH env var."""
    return Path(os.environ.get("NEWS_DB_PATH", DEFAULT_NEWS_DB))


class EventType(str, Enum):
    MACRO = "macro"  # CPI/jobs/GDP prints, central-bank decisions
    POLICY = "policy"  # fiscal, tariffs, sanctions, regulation
    GEOPOLITICAL = "geopolitical"  # conflicts, Hormuz-type disruptions
    ENERGY = "energy"  # OPEC, supply outages, oil-specific
    EARNINGS = "earnings"  # company / sector earnings
    CREDIT = "credit"  # defaults, downgrades, funding stress
    MARKET_STRUCTURE = "market_structure"  # flows, positioning, dealer gamma
    TECH = "tech"  # AI / breakthroughs moving sectors


class NewsEvent(BaseModel):
    """One market-relevant news event. All floats are agent-assessed."""

    model_config = ConfigDict(extra="forbid")  # contract: no invented fields

    id: str = ""  # filled by NewsDB from dedup_key
    published_at: datetime  # when the news broke (UTC)
    source: str  # "Reuters", "Bloomberg", ...
    url: str = ""
    headline: str
    summary: str = ""  # 1-3 sentence extraction
    entities: list[str] = Field(default_factory=list)  # tickers/codes: ["BZ=F","SPY"]
    event_type: EventType
    sentiment: float = Field(ge=-1.0, le=1.0)  # market-impact framing:
    # -1 risk-off/bearish .. +1 risk-on/bullish
    severity: float = Field(ge=0.0, le=1.0)  # expected market-moving magnitude
    reliability: float = Field(ge=0.0, le=1.0)  # source + corroboration trust
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    source_version: str = "unknown"
    source_revision_id: str = "unversioned"
    vendor_first_available_at: datetime | None = None
    vendor_first_available_attested: bool = False
    availability_evidence_sha256: str | None = None
    license_id: str = "unknown"
    license_terms_sha256: str | None = None
    redistribution_allowed: bool = False
    attribution_required: bool = True
    dedup_key: str  # agent-computed, e.g. "reuters|2026-10-18|<slug>"

    @field_validator("sentiment", "severity", "reliability", mode="before")
    @classmethod
    def _strict_news_numeric(cls, value):
        # External LLM/CSV booleans and numeric strings are NOT an
        # observed and properly typed market-news severity measurement.
        if type(value) not in (int, float):
            raise ValueError(
                "news factor metrics require strictly typed numeric evidence"
            )
        try:
            finite = math.isfinite(value)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("news factor metric must be finite") from exc
        if not finite:
            raise ValueError("news factor metric must be finite")
        return value

    @field_validator(
        "published_at", "fetched_at", "vendor_first_available_at", mode="before"
    )
    @classmethod
    def _coerce_dt(cls, v):
        if v is None:
            return None
        if isinstance(v, str):
            v = datetime.fromisoformat(v)
        # A date-only or offset-naive vendor timestamp cannot be made
        # point-in-time safe by silently assigning UTC. This is ambiguous
        # around exchange sessions, DST and news release windows.
        if not isinstance(v, datetime) or v.tzinfo is None:
            raise ValueError("news source timestamps require an explicit UTC offset")
        return v.astimezone(UTC)


    @field_validator("availability_evidence_sha256", "license_terms_sha256")
    @classmethod
    def _metadata_hashes(cls, value):
        if value is not None and not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("metadata evidence must be a lowercase SHA-256 digest")
        return value

    @model_validator(mode="after")
    def _validate_source_and_license_metadata(self):
        if not self.source_version.strip() or not self.source_revision_id.strip():
            raise ValueError("news source version and revision identity are required")
        if not self.license_id.strip():
            raise ValueError("news license identity is required")
        if self.fetched_at < self.published_at:
            raise ValueError("news fetched before source publication")
        if self.vendor_first_available_at is not None:
            if self.vendor_first_available_at < self.published_at:
                raise ValueError("vendor first availability precedes news publication")
            if self.fetched_at < self.vendor_first_available_at:
                raise ValueError("news fetched before vendor first availability")
        if self.vendor_first_available_attested:
            if (
                self.vendor_first_available_at is None
                or self.availability_evidence_sha256 is None
                or self.source_version.lower() == "unknown"
                or self.source_revision_id.lower() == "unversioned"
            ):
                raise ValueError(
                    "vendor first-availability attestation requires timestamp, "
                    "source version, revision identity and evidence digest"
                )
        elif self.availability_evidence_sha256 is not None:
            raise ValueError("unattested news availability cannot carry evidence digest")
        if self.redistribution_allowed and self.license_terms_sha256 is None:
            raise ValueError("news redistribution requires a pinned license terms digest")
        return self

    def to_source_vintage(self, ingested_at: datetime):
        """Bind this event to the common source-vintage contract."""
        from data_loader.source_vintage import make_source_vintage

        payload_hash = hashlib.sha256(self.model_dump_json().encode("utf-8")).hexdigest()
        return make_source_vintage(
            source_id=self.source,
            source_version=self.source_version,
            observation_id=self.dedup_key,
            event_time=self.published_at,
            source_published_at=self.published_at,
            first_available_at=(
                self.vendor_first_available_at
                if self.vendor_first_available_attested
                else None
            ),
            ingested_at=ingested_at,
            revision_id=self.source_revision_id,
            license_id=self.license_id,
            license_terms_sha256=self.license_terms_sha256,
            redistribution_allowed=self.redistribution_allowed,
            attribution_required=self.attribution_required,
            content_sha256=payload_hash,
            vendor_first_available_attested=self.vendor_first_available_attested,
            availability_evidence_sha256=self.availability_evidence_sha256,
        )


def require_news_redistributable(
    event: NewsEvent, *, attribution_provided: bool = False
) -> None:
    """Refuse redistribution without verified rights and required attribution."""
    if not isinstance(attribution_provided, bool):
        raise TypeError("attribution acknowledgement must be boolean")
    if (
        event.license_id.lower() in {"", "unknown", "unverified"}
        or event.license_terms_sha256 is None
        or not event.redistribution_allowed
    ):
        raise PermissionError("news source license does not authorize redistribution")
    if event.attribution_required and not attribution_provided:
        raise PermissionError("news source license requires attribution before redistribution")


_SCHEMA = """
CREATE TABLE IF NOT EXISTS news_events (
    id TEXT PRIMARY KEY,
    published_at TEXT NOT NULL,
    source TEXT NOT NULL,
    url TEXT DEFAULT '',
    headline TEXT NOT NULL,
    summary TEXT DEFAULT '',
    entities TEXT DEFAULT '[]',
    event_type TEXT NOT NULL,
    sentiment REAL NOT NULL,
    severity REAL NOT NULL,
    reliability REAL NOT NULL,
    fetched_at TEXT NOT NULL,
    dedup_key TEXT UNIQUE NOT NULL,
    source_version TEXT NOT NULL DEFAULT 'unknown',
    source_revision_id TEXT NOT NULL DEFAULT 'unversioned',
    vendor_first_available_at TEXT,
    vendor_first_available_attested INTEGER NOT NULL DEFAULT 0,
    availability_evidence_sha256 TEXT,
    license_id TEXT NOT NULL DEFAULT 'unknown',
    license_terms_sha256 TEXT,
    redistribution_allowed INTEGER NOT NULL DEFAULT 0,
    attribution_required INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_news_published ON news_events(published_at);
CREATE INDEX IF NOT EXISTS idx_news_type ON news_events(event_type);
CREATE INDEX IF NOT EXISTS idx_news_severity ON news_events(severity);
CREATE TABLE IF NOT EXISTS news_event_revisions (
    revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dedup_key TEXT NOT NULL,
    event_id TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL,
    payload TEXT NOT NULL,
    receipt_sha256 TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_news_revisions_key
    ON news_event_revisions(dedup_key, revision_id);
CREATE TRIGGER IF NOT EXISTS news_revisions_no_update
BEFORE UPDATE ON news_event_revisions
BEGIN SELECT RAISE(ABORT, 'news revisions append only'); END;
CREATE TRIGGER IF NOT EXISTS news_revisions_no_delete
BEFORE DELETE ON news_event_revisions
BEGIN SELECT RAISE(ABORT, 'news revisions append only'); END;
"""


class NewsDB:
    """SQLite-backed news event store. Writers upsert; readers query."""

    def __init__(self, path: str | Path | None = None, *, clock=None):
        self._clock = clock or (lambda: datetime.now(UTC))
        self.path = Path(path) if path else default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        current_columns = {
            row[1] for row in self.conn.execute("PRAGMA table_info(news_events)")
        }
        current_migrations = {
            "source_version": "TEXT NOT NULL DEFAULT 'unknown'",
            "source_revision_id": "TEXT NOT NULL DEFAULT 'unversioned'",
            "vendor_first_available_at": "TEXT",
            "vendor_first_available_attested": "INTEGER NOT NULL DEFAULT 0",
            "availability_evidence_sha256": "TEXT",
            "license_id": "TEXT NOT NULL DEFAULT 'unknown'",
            "license_terms_sha256": "TEXT",
            "redistribution_allowed": "INTEGER NOT NULL DEFAULT 0",
            "attribution_required": "INTEGER NOT NULL DEFAULT 1",
        }
        for name, definition in current_migrations.items():
            if name not in current_columns:
                self.conn.execute(
                    f"ALTER TABLE news_events ADD COLUMN {name} {definition}"
                )
        self.conn.commit()
        columns = {
            row[1]
            for row in self.conn.execute("PRAGMA table_info(news_event_revisions)")
        }
        if "receipt_sha256" not in columns:
            if self.conn.execute(
                "SELECT 1 FROM news_event_revisions LIMIT 1"
            ).fetchone():
                self.conn.close()
                raise ValueError(
                    "legacy news receipts lack time-bound checksums; "
                    "quarantine and reimport original source records"
                )
            self.conn.execute(
                "ALTER TABLE news_event_revisions ADD COLUMN receipt_sha256 TEXT"
            )
            self.conn.commit()
        # Legacy data had no revision history. Backfill as newly observed
        # TODAY, never pretend those rows were historically available.
        migrated = self.conn.execute(
            "SELECT * FROM news_events WHERE dedup_key NOT IN "
            "(SELECT dedup_key FROM news_event_revisions)"
        ).fetchall()
        now = self._observed_at()
        try:
            self.conn.execute("BEGIN IMMEDIATE")
            # Reopening an unchanged archive for a historical *read* must
            # never require the caller's replay clock to equal current UTC.
            # Enforce monotone time only when migration actually writes.
            if migrated:
                self._check_ingest_order(now)
            for row in migrated:
                event = self._row_to_event(row)
                self._insert_revision(event, self._event_id(event), now)
            self.conn.commit()
        except BaseException:
            self.conn.rollback()
            self.conn.close()
            raise

    def _observed_at(self) -> datetime:
        now = self._clock()
        if not isinstance(now, datetime) or now.tzinfo is None:
            raise ValueError("news ingestion clock must be timezone-aware")
        return now.astimezone(UTC)

    def _check_ingest_order(self, when: datetime) -> None:
        latest = self.conn.execute(
            "SELECT recorded_at FROM news_event_revisions "
            "ORDER BY revision_id DESC LIMIT 1"
        ).fetchone()
        if latest is not None:
            previous = datetime.fromisoformat(latest["recorded_at"])
            if previous.tzinfo is None or when < previous.astimezone(UTC):
                raise ValueError("news revision ingestion clock moved backward")

    @staticmethod
    def _verify_revision_receipt(row: sqlite3.Row) -> None:
        body = row["payload"]
        digest = hashlib.sha256(body.encode()).hexdigest()
        bound = receipt_sha256(
            kind="news_revision",
            identity=[row["dedup_key"], row["event_id"]],
            recorded_at=row["recorded_at"],
            payload_sha256=row["payload_sha256"],
        )
        if digest != row["payload_sha256"] or bound != row["receipt_sha256"]:
            raise ValueError("news revision receipt integrity failure")

    def _insert_revision(self, ev: NewsEvent, eid: str, when: datetime) -> None:
        payload = ev.model_copy(update={"id": eid}).model_dump_json()
        digest = hashlib.sha256(payload.encode()).hexdigest()
        at = when.isoformat()
        receipt = receipt_sha256(
            kind="news_revision",
            identity=[ev.dedup_key, eid],
            recorded_at=at,
            payload_sha256=digest,
        )
        self.conn.execute(
            "INSERT INTO news_event_revisions"
            "(dedup_key,event_id,recorded_at,payload_sha256,payload,receipt_sha256)"
            "VALUES(?,?,?,?,?,?)",
            (ev.dedup_key, eid, at, digest, payload, receipt),
        )

    @staticmethod
    def _event_id(ev: NewsEvent) -> str:
        return ev.id or hashlib.sha1(ev.dedup_key.encode()).hexdigest()[:16]

    def _upsert_in_tx(self, ev: NewsEvent, when: datetime) -> str:
        """Commit *neither* current nor historical row until both succeed.

        Do not trust a typed Pydantic instance: model_copy(update=...) skips
        validation. Enforce the model again at the DB persistence boundary.
        """
        if not isinstance(ev, NewsEvent):
            raise TypeError("news ingestion requires validated NewsEvent")
        # model_copy(update=...) bypasses validation. JSON serialization
        # before validating can turn a forged boolean severity=True into
        # the seemingly credible 1.0; check native Python field types
        # first, then serialize only the validated canonical NewsEvent.
        ev = NewsEvent.model_validate(ev.__dict__)
        if (
            not ev.source.strip()
            or not ev.headline.strip()
            or not ev.dedup_key.strip()
            or ev.published_at > ev.fetched_at
            or ev.fetched_at.astimezone(UTC) > when
        ):
            raise ValueError("invalid or future news source availability")
        eid = self._event_id(ev)
        old = self.conn.execute(
            "SELECT id FROM news_events WHERE dedup_key=?", (ev.dedup_key,)
        ).fetchone()
        if old is not None and old["id"] != eid:
            raise ValueError("news dedup identity cannot change across revisions")
        # Exact provider retries are idempotent, not a new historical fact.
        # Verify last revision's digest before trusting its payload.
        previous = self.conn.execute(
            "SELECT dedup_key,event_id,recorded_at,payload,payload_sha256,"
            "receipt_sha256 FROM news_event_revisions "
            "WHERE dedup_key=? ORDER BY revision_id DESC LIMIT 1",
            (ev.dedup_key,),
        ).fetchone()
        payload = ev.model_copy(update={"id": eid}).model_dump_json()
        if previous is not None:
            self._verify_revision_receipt(previous)
            if previous["payload"] == payload:
                return eid
        self.conn.execute(
            """INSERT INTO news_events
               (id, published_at, source, url, headline, summary, entities,
                event_type, sentiment, severity, reliability, fetched_at,
                dedup_key, source_version, source_revision_id,
                vendor_first_available_at, vendor_first_available_attested,
                availability_evidence_sha256, license_id, license_terms_sha256,
                redistribution_allowed, attribution_required)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(dedup_key) DO UPDATE SET
                 published_at=excluded.published_at, source=excluded.source,
                 url=excluded.url, headline=excluded.headline,
                 summary=excluded.summary, entities=excluded.entities,
                 event_type=excluded.event_type, sentiment=excluded.sentiment,
                 severity=excluded.severity, reliability=excluded.reliability,
                 fetched_at=excluded.fetched_at,
                 source_version=excluded.source_version,
                 source_revision_id=excluded.source_revision_id,
                 vendor_first_available_at=excluded.vendor_first_available_at,
                 vendor_first_available_attested=excluded.vendor_first_available_attested,
                 availability_evidence_sha256=excluded.availability_evidence_sha256,
                 license_id=excluded.license_id,
                 license_terms_sha256=excluded.license_terms_sha256,
                 redistribution_allowed=excluded.redistribution_allowed,
                 attribution_required=excluded.attribution_required""",
            (
                eid,
                ev.published_at.isoformat(),
                ev.source,
                ev.url,
                ev.headline,
                ev.summary,
                json.dumps(ev.entities),
                ev.event_type.value,
                ev.sentiment,
                ev.severity,
                ev.reliability,
                ev.fetched_at.isoformat(),
                ev.dedup_key,
                ev.source_version,
                ev.source_revision_id,
                ev.vendor_first_available_at.isoformat()
                if ev.vendor_first_available_at is not None
                else None,
                int(ev.vendor_first_available_attested),
                ev.availability_evidence_sha256,
                ev.license_id,
                ev.license_terms_sha256,
                int(ev.redistribution_allowed),
                int(ev.attribution_required),
            ),
        )
        self._insert_revision(ev, eid, when)
        return eid

    def _verify_current_view(self) -> None:
        """Verify mutable news_events against ALL immutable revision receipts.

        The convenient current table is not itself a PIT source of truth.
        A changed or removed row cannot be allowed to silently replace its
        latest source revision, even for a current-day briefing.
        """
        latest: dict[str, NewsEvent] = {}
        for row in self.conn.execute(
            "SELECT dedup_key,event_id,recorded_at,payload,payload_sha256,"
            "receipt_sha256 FROM news_event_revisions ORDER BY revision_id"
        ):
            self._verify_revision_receipt(row)
            event = NewsEvent.model_validate_json(row["payload"])
            if event.dedup_key != row["dedup_key"] or event.id != row["event_id"]:
                raise ValueError("news current/revision consistency failure")
            latest[event.dedup_key] = event
        current = self.conn.execute("SELECT * FROM news_events").fetchall()
        if len(current) != len(latest):
            raise ValueError("news current/revision consistency failure")
        for row in current:
            try:
                event = self._row_to_event(row)
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError("news current/revision consistency failure") from exc
            expected = latest.pop(event.dedup_key, None)
            if expected is None or event.model_dump(mode="json") != expected.model_dump(
                mode="json"
            ):
                raise ValueError("news current/revision consistency failure")
        if latest:
            raise ValueError("news current/revision consistency failure")

    def upsert(self, ev: NewsEvent) -> str:
        """Atomically commit current and immutable historical revisions."""
        when = self._observed_at()
        try:
            self.conn.execute("BEGIN IMMEDIATE")
            self._verify_current_view()
            self._check_ingest_order(when)
            eid = self._upsert_in_tx(ev, when)
            self.conn.commit()
            return eid
        except BaseException:
            self.conn.rollback()
            raise

    def upsert_many(self, events: list[NewsEvent]) -> list[str]:
        """An invalid item must not leave a partially published news batch."""
        if not isinstance(events, list):
            raise TypeError("news ingestion batch must be a list")
        if not events:
            return []
        when = self._observed_at()
        try:
            self.conn.execute("BEGIN IMMEDIATE")
            self._verify_current_view()
            self._check_ingest_order(when)
            ids = [self._upsert_in_tx(event, when) for event in events]
            self.conn.commit()
            return ids
        except BaseException:
            self.conn.rollback()
            raise

    def _selected_revisions_asof(
        self, cutoff: datetime
    ) -> dict[str, tuple[NewsEvent, datetime]]:
        """Snapshot selected *revision* together with its actual local receipt.

        Historical factor/event studies must not re-date revised story
        payloads to the first publication or the first unchanged version.
        """
        chosen: dict[str, tuple[NewsEvent, datetime]] = {}
        rows = self.conn.execute(
            "SELECT dedup_key,event_id,recorded_at,payload,payload_sha256,"
            "receipt_sha256 FROM news_event_revisions "
            "ORDER BY revision_id ASC"
        ).fetchall()
        for row in rows:
            # Verify BEFORE time-filtering. A forged availability timestamp
            # cannot make a future revision appear to be past evidence.
            self._verify_revision_receipt(row)
            recorded = datetime.fromisoformat(row["recorded_at"])
            if recorded.tzinfo is None:
                raise ValueError("news revision has no verified UTC receipt")
            recorded = recorded.astimezone(UTC)
            if recorded > cutoff:
                continue
            payload = row["payload"]
            e = NewsEvent.model_validate_json(payload)
            if (
                e.published_at.astimezone(UTC) > cutoff
                or e.fetched_at.astimezone(UTC) > cutoff
            ):
                continue
            if e.dedup_key != row["dedup_key"] or e.id != row["event_id"]:
                raise ValueError("news revision identity mismatch")
            chosen[e.dedup_key] = (e, recorded)
        return chosen

    def query_with_receipts(
        self, *, available_asof: datetime, **filters
    ) -> list[tuple[NewsEvent, datetime]]:
        """Read the same PIT snapshot as query(), retaining revision timestamps.

        The second value is the *local* ingestion of that exact revision,
        not a vendor signature, trusted clock or proof of source truth.
        """
        cutoff = _aware(available_asof)
        events = self.query(available_asof=cutoff, **filters)
        versions = self._selected_revisions_asof(cutoff)
        return [(event, versions[event.dedup_key][1]) for event in events]

    def query(
        self,
        since: datetime | None = None,
        until: datetime | None = None,
        entities: list[str] | None = None,
        event_types: list[EventType | str] | None = None,
        min_severity: float = 0.0,
        limit: int = 500,
        available_asof: datetime | None = None,
    ) -> list[NewsEvent]:
        """Read events; optionally forbid future or late-ingested information.

        Historical replay MUST supply available_asof, because publication
        time is not the same as the time our process first observed a story.
        This avoids admitting retrospectively imported headlines. It does
        not replace an immutable revision-versioned event archive: upserts
        can overwrite old records, making historical replay incomplete.
        """
        # Do not let current-day briefings or historical replays consume
        # different values than the append-only source revision archive.
        self._verify_current_view()
        if available_asof is not None:
            if available_asof.tzinfo is None:
                raise ValueError("available_asof must include a timezone")
            cutoff = available_asof.astimezone(UTC)
            evs = [event for event, _ in self._selected_revisions_asof(cutoff).values()]
            if since is not None:
                evs = [e for e in evs if e.published_at >= _aware(since)]
            if until is not None:
                evs = [e for e in evs if e.published_at <= _aware(until)]
            if entities:
                want = {e.upper() for e in entities}
                evs = [
                    e for e in evs if want.intersection(x.upper() for x in e.entities)
                ]
            if event_types:
                types = {
                    e.value if isinstance(e, EventType) else str(e) for e in event_types
                }
                evs = [e for e in evs if e.event_type.value in types]
            evs = [e for e in evs if e.severity >= min_severity]
            return sorted(evs, key=lambda e: e.published_at, reverse=True)[:limit]
        # Timestamp strings with different explicit UTC offsets do not
        # have chronological SQL-lexicographic ordering. Read current
        # revision records then filter/sort in UTC before applying LIMIT
        # or the requested entity filter; never truncate eligible results.
        out = [
            event
            for event, _ in self._selected_revisions_asof(self._observed_at()).values()
        ]
        if since is not None:
            cutoff = _aware(since)
            out = [e for e in out if e.published_at >= cutoff]
        if until is not None:
            cutoff = _aware(until)
            out = [e for e in out if e.published_at <= cutoff]
        if event_types:
            types = {
                e.value if isinstance(e, EventType) else str(e) for e in event_types
            }
            out = [e for e in out if e.event_type.value in types]
        out = [e for e in out if e.severity >= min_severity]
        if entities:
            want = {e.upper() for e in entities}
            out = [e for e in out if want & {x.upper() for x in e.entities}]
        out.sort(key=lambda e: e.published_at.astimezone(UTC), reverse=True)
        return out[:limit]

    def point_in_time_sentiment(
        self,
        price_index,
        *,
        entity: str | None = None,
        lookback_days: int = 7,
        session_calendar=None,
        venue: str = "XNYS",
        strict_calendar: bool = False,
    ):
        """Build daily sentiment using ONLY records already seen by each close.

        A venue-specific source-stamped calendar can supply the exact
        session close, including NYSE early closes and 24/7 crypto. With
        strict_calendar=True, a naive daily index without a calendar FAILS
        CLOSED. The default legacy NY 16:00 fallback is retained only for
        compatibility with older research tests, never a production claim.
        This slow reference implementation is correctness-first.
        """
        if lookback_days <= 0:
            raise ValueError("lookback_days must be positive")
        index = pd.DatetimeIndex(price_index)
        if len(index) == 0 or self.count() == 0:
            return pd.Series(dtype=float, name="news_sentiment")
        values = []
        for date in index:
            at = pd.Timestamp(date)
            if at.tzinfo is None:
                if at != at.normalize():
                    raise ValueError("intraday session data require explicit timezone")
                if session_calendar is not None:
                    at = pd.Timestamp(
                        session_calendar.observed_at(at.date(), venue=venue)
                    )
                elif strict_calendar:
                    raise ValueError(
                        "historical daily news needs an explicit session calendar"
                    )
                else:
                    at = at.tz_localize("America/New_York") + pd.Timedelta(hours=16)
            cutoff = at.to_pydatetime()
            seen = self.query(
                available_asof=cutoff,
                since=(at - pd.Timedelta(days=lookback_days)).to_pydatetime(),
                entities=[entity] if entity else None,
                limit=100_000,
            )
            if not seen:
                values.append(0.0)
            else:
                weights = [e.severity for e in seen]
                total = sum(weights)
                values.append(
                    float(
                        sum(e.sentiment * e.severity for e in seen) / total
                        if total > 0
                        else sum(e.sentiment for e in seen) / len(seen)
                    )
                )
        return pd.Series(values, index=index, name="news_sentiment")

    def count(self) -> int:
        self._verify_current_view()
        return self.conn.execute("SELECT COUNT(*) FROM news_events").fetchone()[0]

    @staticmethod
    def _row_to_event(r: sqlite3.Row) -> NewsEvent:
        d = dict(r)
        d["entities"] = json.loads(d["entities"] or "[]")
        d["event_type"] = EventType(d["event_type"])
        d["vendor_first_available_attested"] = bool(
            d.get("vendor_first_available_attested", False)
        )
        d["redistribution_allowed"] = bool(d.get("redistribution_allowed", False))
        d["attribution_required"] = bool(d.get("attribution_required", True))
        return NewsEvent(**d)

    def query_source_use_receipts(
        self, *, available_asof: datetime, **filters
    ):
        """Return content-addressed source-use receipts for a news PIT snapshot."""
        from data_loader.source_vintage import select_asof_vintage

        cutoff = _aware(available_asof)
        receipts = []
        for event, recorded_at in self.query_with_receipts(
            available_asof=cutoff, **filters
        ):
            vintage = event.to_source_vintage(recorded_at)
            receipts.append(
                select_asof_vintage(
                    [vintage],
                    observation_id=event.dedup_key,
                    decision_asof=cutoff,
                    source_id=event.source,
                    require_vendor_attestation=event.vendor_first_available_attested,
                    allow_local_first_observed=not event.vendor_first_available_attested,
                )
            )
        return receipts

    def query_for_distribution(
        self,
        *,
        available_asof: datetime | None = None,
        attribution_provided: bool = False,
        **filters,
    ) -> list[NewsEvent]:
        """Return news only when rights and attribution requirements are met."""
        cutoff = self._observed_at() if available_asof is None else _aware(available_asof)
        from data_loader.source_vintage import require_redistributable

        receipts = self.query_source_use_receipts(
            available_asof=cutoff, **filters
        )
        for receipt in receipts:
            require_redistributable(
                receipt, attribution_provided=attribution_provided
            )
        return self.query(available_asof=cutoff, **filters)

    def close(self):
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def __del__(self):
        connection = getattr(self, "conn", None)
        if connection is not None:
            connection.close()


def _aware(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        raise ValueError("historical news cutoff must include timezone")
    return dt.astimezone(UTC)


def _iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.isoformat()


def daily_sentiment(
    db: NewsDB,
    entity: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    *,
    available_asof: datetime | None = None,
) -> pd.Series:
    """Severity-weighted current or expressly point-in-time news snapshot.

    Without a historical window this is a CURRENT news summary, not an
    ex-ante historical feature. Historical start/end windows require an
    explicit availability cutoff; publication date alone does not prove a
    revision was in the archive then. For per-session historical modeling,
    use point_in_time_sentiment, which applies a distinct cutoff per bar.
    Empty DB -> empty Series.
    """
    if (start is not None or end is not None) and available_asof is None:
        raise ValueError("historical daily sentiment requires available_asof")
    if available_asof is not None:
        cutoff = _aware(available_asof)
        if end is not None and cutoff > _aware(end):
            raise ValueError("news availability cutoff cannot follow historical end")
    evs = db.query(
        since=start,
        until=end,
        available_asof=available_asof,
        entities=[entity] if entity else None,
        limit=100_000,
    )
    if not evs:
        return pd.Series(dtype=float)
    df = pd.DataFrame(
        [
            {
                "day": pd.Timestamp(e.published_at).normalize(),
                "sentiment": e.sentiment,
                "severity": e.severity,
            }
            for e in evs
        ]
    )
    # severity-weighted mean; fall back to plain mean when weights sum to 0
    num = (df["sentiment"] * df["severity"]).groupby(df["day"]).sum()
    den = df["severity"].groupby(df["day"]).sum()
    plain = df["sentiment"].groupby(df["day"]).mean()
    s = (num / den).where(den > 0, plain)
    s.index = (
        pd.DatetimeIndex(s.index).tz_convert(None)
        if s.index.tz is not None
        else s.index
    )
    return s.sort_index()


def top_news_events(
    db_path: str | Path | None = None,
    since_days: int = 7,
    min_severity: float = 0.35,
    limit: int = 8,
) -> list[dict]:
    """Top recent events for the briefing. Missing/empty DB -> []."""
    path = Path(db_path) if db_path else default_db_path()
    if not path.exists():
        return []
    db = NewsDB(path)
    try:
        since = datetime.now(UTC) - pd.Timedelta(days=since_days)
        evs = db.query_for_distribution(
            available_asof=datetime.now(UTC),
            attribution_provided=True,
            since=since,
            min_severity=min_severity,
            limit=limit,
        )
        return [
            {
                "published_at": e.published_at.strftime("%Y-%m-%d"),
                "source": e.source,
                "url": e.url,
                "headline": e.headline,
                "event_type": e.event_type.value,
                "sentiment": round(e.sentiment, 2),
                "severity": round(e.severity, 2),
                "entities": e.entities,
                "source_version": e.source_version,
                "source_revision_id": e.source_revision_id,
                "vendor_first_available_at": (
                    e.vendor_first_available_at.isoformat()
                    if e.vendor_first_available_at is not None
                    else None
                ),
                "vendor_first_available_attested": e.vendor_first_available_attested,
                "availability_evidence_sha256": e.availability_evidence_sha256,
                "license_id": e.license_id,
                "license_terms_sha256": e.license_terms_sha256,
                "redistribution_allowed": e.redistribution_allowed,
                "attribution_required": e.attribution_required,
            }
            for e in evs
        ]
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Contract validator: the news agent's front door
# ---------------------------------------------------------------------------

from dataclasses import dataclass
from dataclasses import field as _dc_field


@dataclass
class ValidationReport:
    """Batch validation result. Never raises on bad items -- the agent
    fixes what is listed under `invalid` and re-runs."""

    valid: list[NewsEvent] = _dc_field(default_factory=list)
    invalid: list[dict] = _dc_field(default_factory=list)
    # invalid item: {"index": int, "errors": [{"field": str, "message": str}],
    #                "raw_keys": [str]}

    @property
    def ok(self) -> bool:
        return not self.invalid

    def summary(self) -> str:
        n = len(self.valid) + len(self.invalid)
        lines = [f"news contract validation: {len(self.valid)}/{n} valid"]
        for item in self.invalid:
            lines.append(f"  [item {item['index']}] keys={item['raw_keys']}")
            for e in item["errors"]:
                lines.append(f"    - {e['field'] or '<item>'}: {e['message']}")
        return "\n".join(lines)


def validate_news_events(payloads: list[dict]) -> ValidationReport:
    """Validate raw extracted dicts against the NewsEvent contract.

    This is what the news agent runs BEFORE writing: anything in
    `report.invalid` must be fixed; `report.valid` is safe to upsert.
    """
    report = ValidationReport()
    for i, p in enumerate(payloads):
        if not isinstance(p, dict):
            report.invalid.append(
                {
                    "index": i,
                    "errors": [
                        {
                            "field": None,
                            "message": f"expected a JSON object, got "
                            f"{type(p).__name__}",
                        }
                    ],
                    "raw_keys": [],
                }
            )
            continue
        try:
            report.valid.append(NewsEvent(**p))
        except ValidationError as e:
            report.invalid.append(
                {
                    "index": i,
                    "errors": [
                        {
                            "field": ".".join(str(x) for x in err["loc"])
                            if err["loc"]
                            else None,
                            "message": err["msg"],
                        }
                        for err in e.errors()
                    ],
                    "raw_keys": sorted(p.keys()),
                }
            )
    return report


def _cli_validate(path: str) -> int:
    import json

    payloads = json.loads(Path(path).read_text())
    if isinstance(payloads, dict):
        payloads = [payloads]
    report = validate_news_events(payloads)
    print(report.summary())
    return 0 if report.ok else 1


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 3 and sys.argv[1] == "validate":
        sys.exit(_cli_validate(sys.argv[2]))
    print("usage: python -m data_loader.news validate events.json")
    sys.exit(2)
