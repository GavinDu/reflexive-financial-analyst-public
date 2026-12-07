"""SQLite event-lifecycle store separate from the immutable NewsDB contract."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

STATUSES = {"unexplained", "investigating", "monitoring", "resolved", "dismissed"}
TRANSITIONS = {
    "unexplained": {"investigating", "dismissed"},
    "investigating": {"monitoring", "resolved", "dismissed"},
    "monitoring": {"investigating", "resolved", "dismissed"},
    "resolved": set(),
    "dismissed": set(),
}


class AnomalyStore:
    def __init__(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA busy_timeout=5000")
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS anomaly_events (
                event_id TEXT PRIMARY KEY, status TEXT NOT NULL,
                first_observed_at TEXT NOT NULL, last_detected_at TEXT NOT NULL,
                payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS anomaly_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT NOT NULL,
                observed_at TEXT NOT NULL, action TEXT NOT NULL, detail TEXT NOT NULL);
        """)

    def upsert(self, event: dict) -> None:
        event_id = str(event["event_id"])
        with self.conn:
            old = self.conn.execute(
                "SELECT status,payload FROM anomaly_events WHERE event_id=?",
                (event_id,),
            ).fetchone()
            if old is None:
                data = dict(event)
                data["status"] = "unexplained"
                self.conn.execute(
                    "INSERT INTO anomaly_events VALUES (?,?,?,?,?)",
                    (
                        event_id,
                        "unexplained",
                        event["first_observed_at"],
                        event["detected_at"],
                        json.dumps(data, sort_keys=True),
                    ),
                )
                self._audit(
                    event_id, event["detected_at"], "discovered", "initial detection"
                )
            else:
                # Preserve reviewed status while incorporating genuinely new
                # rebroadcast/source links; repeats remain audit-idempotent.
                data = json.loads(old["payload"])
                before = set(data.get("news_refs") or [])
                added = set(event.get("news_refs") or []) - before
                if added:
                    data["news_refs"] = sorted(before | added)
                    data["distinct_sources"] = sorted(
                        set(data.get("distinct_sources") or [])
                        | set(event.get("distinct_sources") or [])
                    )
                    data["source_count"] = len(data["distinct_sources"])
                    data["report_count"] = max(
                        int(data.get("report_count") or 0),
                        int(event.get("report_count") or 0),
                    )
                    self._audit(
                        event_id,
                        event["detected_at"],
                        "new_sources",
                        ",".join(sorted(added)),
                    )
                self.conn.execute(
                    "UPDATE anomaly_events SET last_detected_at=?,payload=? WHERE event_id=?",
                    (event["detected_at"], json.dumps(data, sort_keys=True), event_id),
                )

    def transition(
        self, event_id: str, target: str, *, reason: str, at: str | None = None
    ) -> None:
        if target not in STATUSES or not reason.strip():
            raise ValueError("known status and nonempty reason required")
        row = self.conn.execute(
            "SELECT status,payload FROM anomaly_events WHERE event_id=?", (event_id,)
        ).fetchone()
        if row is None:
            raise KeyError(event_id)
        if target not in TRANSITIONS[row["status"]]:
            raise ValueError(f"illegal transition: {row['status']} -> {target}")
        data = json.loads(row["payload"])
        data["status"] = target
        stamp = at or datetime.now(UTC).isoformat()
        with self.conn:
            self.conn.execute(
                "UPDATE anomaly_events SET status=?,payload=? WHERE event_id=?",
                (target, json.dumps(data, sort_keys=True), event_id),
            )
            self._audit(event_id, stamp, f"status:{target}", reason)

    def _audit(self, event_id: str, at: str, action: str, detail: str) -> None:
        self.conn.execute(
            "INSERT INTO anomaly_audit(event_id,observed_at,action,detail) VALUES(?,?,?,?)",
            (event_id, at, action, detail),
        )

    def query(self, status: str | None = None, limit: int = 100) -> list[dict]:
        if status is not None and status not in STATUSES:
            raise ValueError("unknown status")
        q = "SELECT payload FROM anomaly_events"
        args: list = []
        if status:
            q += " WHERE status=?"
            args.append(status)
        q += " ORDER BY last_detected_at DESC LIMIT ?"
        args.append(limit)
        return [json.loads(r[0]) for r in self.conn.execute(q, args)]

    def close(self) -> None:
        self.conn.close()
