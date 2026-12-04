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
import os
import sqlite3
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

DEFAULT_NEWS_DB = Path("news/news.sqlite3")


def default_db_path() -> Path:
    """DB location; override with the NEWS_DB_PATH env var."""
    return Path(os.environ.get("NEWS_DB_PATH", DEFAULT_NEWS_DB))


class EventType(str, Enum):
    MACRO = "macro"                    # CPI/jobs/GDP prints, central-bank decisions
    POLICY = "policy"                  # fiscal, tariffs, sanctions, regulation
    GEOPOLITICAL = "geopolitical"      # conflicts, Hormuz-type disruptions
    ENERGY = "energy"                  # OPEC, supply outages, oil-specific
    EARNINGS = "earnings"              # company / sector earnings
    CREDIT = "credit"                  # defaults, downgrades, funding stress
    MARKET_STRUCTURE = "market_structure"  # flows, positioning, dealer gamma
    TECH = "tech"                      # AI / breakthroughs moving sectors


class NewsEvent(BaseModel):
    """One market-relevant news event. All floats are agent-assessed."""

    model_config = ConfigDict(extra="forbid")  # contract: no invented fields

    id: str = ""                       # filled by NewsDB from dedup_key
    published_at: datetime             # when the news broke (UTC)
    source: str                        # "Reuters", "Bloomberg", ...
    url: str = ""
    headline: str
    summary: str = ""                  # 1-3 sentence extraction
    entities: list[str] = Field(default_factory=list)  # tickers/codes: ["BZ=F","SPY"]
    event_type: EventType
    sentiment: float = Field(ge=-1.0, le=1.0)   # market-impact framing:
                                                # -1 risk-off/bearish .. +1 risk-on/bullish
    severity: float = Field(ge=0.0, le=1.0)     # expected market-moving magnitude
    reliability: float = Field(ge=0.0, le=1.0)  # source + corroboration trust
    fetched_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc))
    dedup_key: str                     # agent-computed, e.g. "reuters|2026-10-18|<slug>"

    @field_validator("published_at", "fetched_at", mode="before")
    @classmethod
    def _coerce_dt(cls, v):
        if isinstance(v, str):
            v = datetime.fromisoformat(v)
        if v.tzinfo is None:
            v = v.replace(tzinfo=timezone.utc)
        return v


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
    dedup_key TEXT UNIQUE NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_news_published ON news_events(published_at);
CREATE INDEX IF NOT EXISTS idx_news_type ON news_events(event_type);
CREATE INDEX IF NOT EXISTS idx_news_severity ON news_events(severity);
"""


class NewsDB:
    """SQLite-backed news event store. Writers upsert; readers query."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    @staticmethod
    def _event_id(ev: NewsEvent) -> str:
        return ev.id or hashlib.sha1(
            ev.dedup_key.encode()).hexdigest()[:16]

    def upsert(self, ev: NewsEvent) -> str:
        """Insert or replace on dedup_key. Returns the event id."""
        eid = self._event_id(ev)
        self.conn.execute(
            """INSERT INTO news_events
               (id, published_at, source, url, headline, summary, entities,
                event_type, sentiment, severity, reliability, fetched_at,
                dedup_key)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(dedup_key) DO UPDATE SET
                 published_at=excluded.published_at, source=excluded.source,
                 url=excluded.url, headline=excluded.headline,
                 summary=excluded.summary, entities=excluded.entities,
                 event_type=excluded.event_type, sentiment=excluded.sentiment,
                 severity=excluded.severity, reliability=excluded.reliability,
                 fetched_at=excluded.fetched_at""",
            (eid, ev.published_at.isoformat(), ev.source, ev.url,
             ev.headline, ev.summary, json.dumps(ev.entities),
             ev.event_type.value, ev.sentiment, ev.severity, ev.reliability,
             ev.fetched_at.isoformat(), ev.dedup_key))
        self.conn.commit()
        return eid

    def upsert_many(self, events: list[NewsEvent]) -> list[str]:
        return [self.upsert(e) for e in events]

    def query(self, since: datetime | None = None,
              until: datetime | None = None,
              entities: list[str] | None = None,
              event_types: list[EventType | str] | None = None,
              min_severity: float = 0.0,
              limit: int = 500) -> list[NewsEvent]:
        """Read events. The core analyst's only way in."""
        q, args = ["SELECT * FROM news_events"], []
        conds = []
        if since:
            conds.append("published_at >= ?")
            args.append(_iso(since))
        if until:
            conds.append("published_at <= ?")
            args.append(_iso(until))
        if event_types:
            vals = [t.value if isinstance(t, EventType) else t
                    for t in event_types]
            conds.append(f"event_type IN ({','.join('?' * len(vals))})")
            args.extend(vals)
        if min_severity > 0:
            conds.append("severity >= ?")
            args.append(min_severity)
        if conds:
            q.append("WHERE " + " AND ".join(conds))
        q.append("ORDER BY published_at DESC LIMIT ?")
        args.append(limit)
        rows = self.conn.execute(" ".join(q), args).fetchall()
        out = [self._row_to_event(r) for r in rows]
        if entities:
            want = {e.upper() for e in entities}
            out = [e for e in out
                   if want & {x.upper() for x in e.entities}]
        return out

    def count(self) -> int:
        return self.conn.execute(
            "SELECT COUNT(*) FROM news_events").fetchone()[0]

    @staticmethod
    def _row_to_event(r: sqlite3.Row) -> NewsEvent:
        d = dict(r)
        d["entities"] = json.loads(d["entities"] or "[]")
        d["event_type"] = EventType(d["event_type"])
        return NewsEvent(**d)

    def close(self):
        self.conn.close()


def _iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


def daily_sentiment(db: NewsDB, entity: str | None = None,
                    start: datetime | None = None,
                    end: datetime | None = None) -> pd.Series:
    """Severity-weighted mean sentiment per calendar day.

    Empty DB -> empty Series (callers degrade gracefully, never crash).
    """
    evs = db.query(since=start, until=end,
                   entities=[entity] if entity else None, limit=100_000)
    if not evs:
        return pd.Series(dtype=float)
    df = pd.DataFrame([{"day": pd.Timestamp(e.published_at).normalize(),
                        "sentiment": e.sentiment,
                        "severity": e.severity} for e in evs])
    g = df.groupby("day")
    # severity-weighted mean; fall back to plain mean when weights sum to 0
    num = (df["sentiment"] * df["severity"]).groupby(df["day"]).sum()
    den = df["severity"].groupby(df["day"]).sum()
    plain = df["sentiment"].groupby(df["day"]).mean()
    s = (num / den).where(den > 0, plain)
    s.index = pd.DatetimeIndex(s.index).tz_convert(None) \
        if s.index.tz is not None else s.index
    return s.sort_index()


def top_news_events(db_path: str | Path | None = None, since_days: int = 7,
                    min_severity: float = 0.35, limit: int = 8) -> list[dict]:
    """Top recent events for the briefing. Missing/empty DB -> []."""
    path = Path(db_path) if db_path else default_db_path()
    if not path.exists():
        return []
    db = NewsDB(path)
    try:
        since = datetime.now(timezone.utc) - pd.Timedelta(days=since_days)
        evs = db.query(since=since, min_severity=min_severity, limit=limit)
        return [{"published_at": e.published_at.strftime("%Y-%m-%d"),
                 "source": e.source, "headline": e.headline,
                 "event_type": e.event_type.value,
                 "sentiment": round(e.sentiment, 2),
                 "severity": round(e.severity, 2),
                 "entities": e.entities} for e in evs]
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Contract validator: the news agent's front door
# ---------------------------------------------------------------------------

from dataclasses import dataclass, field as _dc_field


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
            lines.append(f"  [item {item['index']}] "
                         f"keys={item['raw_keys']}")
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
            report.invalid.append({
                "index": i,
                "errors": [{"field": None,
                            "message": f"expected a JSON object, got "
                                       f"{type(p).__name__}"}],
                "raw_keys": [],
            })
            continue
        try:
            report.valid.append(NewsEvent(**p))
        except ValidationError as e:
            report.invalid.append({
                "index": i,
                "errors": [{"field": ".".join(str(x) for x in err["loc"])
                            if err["loc"] else None,
                            "message": err["msg"]}
                           for err in e.errors()],
                "raw_keys": sorted(p.keys()),
            })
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
