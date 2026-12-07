"""SQLite persistence with an append-only audit trail.

Every mutation logs an AuditEvent. Nothing is ever hard-deleted: contradictory
relationships are retained so competing hypotheses stay visible.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .models import AuditEvent, Case, Evidence, Node, Relationship, Review, utcnow

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT DEFAULT '',
    status TEXT DEFAULT 'open',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    type TEXT NOT NULL,
    label TEXT NOT NULL,
    description TEXT DEFAULT '',
    occurred_at TEXT,
    approved INTEGER DEFAULT 0,
    FOREIGN KEY (case_id) REFERENCES cases(id)
);
CREATE TABLE IF NOT EXISTS relationships (
    id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    rel_type TEXT NOT NULL,
    confidence REAL NOT NULL,
    rationale TEXT DEFAULT '',
    evidence_ids TEXT DEFAULT '[]',
    validated INTEGER DEFAULT 0,
    created_by TEXT DEFAULT 'human',
    FOREIGN KEY (case_id) REFERENCES cases(id)
);
CREATE TABLE IF NOT EXISTS evidence (
    id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    title TEXT NOT NULL,
    source TEXT NOT NULL,
    collected_at TEXT NOT NULL,
    content_ref TEXT DEFAULT '',
    reliability REAL DEFAULT 0.5,
    FOREIGN KEY (case_id) REFERENCES cases(id)
);
CREATE TABLE IF NOT EXISTS reviews (
    id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    hypothesis_id TEXT NOT NULL,
    decision TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    note TEXT DEFAULT '',
    evidence_considered TEXT DEFAULT '[]',
    decided_at TEXT NOT NULL,
    FOREIGN KEY (case_id) REFERENCES cases(id)
);
CREATE TABLE IF NOT EXISTS audit_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    details TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_nodes_case ON nodes(case_id);
CREATE INDEX IF NOT EXISTS idx_rel_case ON relationships(case_id);
CREATE INDEX IF NOT EXISTS idx_audit_case ON audit_events(case_id);
CREATE TABLE IF NOT EXISTS belief_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,
    hypothesis_id TEXT NOT NULL,
    prior REAL NOT NULL,
    posterior REAL NOT NULL,
    observed TEXT DEFAULT '{}',
    do_intervention TEXT DEFAULT '{}',
    FOREIGN KEY (case_id) REFERENCES cases(id)
);
CREATE INDEX IF NOT EXISTS idx_belief_case ON belief_snapshots(case_id);
"""


class Store:
    def __init__(self, path: str | Path = "investigator.sqlite3"):
        self.path = str(path)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    # -- audit -----------------------------------------------------------
    def _audit(self, case_id: str, actor: str, action: str, details: dict | str = ""):
        if isinstance(details, dict):
            details = json.dumps(details, default=str)
        self.conn.execute(
            "INSERT INTO audit_events (case_id, ts, actor, action, details)"
            " VALUES (?, ?, ?, ?, ?)",
            (case_id, utcnow().isoformat(), actor, action, details),
        )

    # -- cases -----------------------------------------------------------
    def create_case(self, case: Case, actor: str = "cli") -> Case:
        self.conn.execute(
            "INSERT INTO cases (id, title, description, status, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (
                case.id,
                case.title,
                case.description,
                case.status,
                case.created_at.isoformat(),
            ),
        )
        self._audit(case.id, actor, "case.created", {"title": case.title})
        self.conn.commit()
        return case

    def get_case(self, case_id: str) -> Case | None:
        row = self.conn.execute(
            "SELECT * FROM cases WHERE id = ?", (case_id,)
        ).fetchone()
        return Case(**dict(row)) if row else None

    # -- nodes -----------------------------------------------------------
    def add_node(self, node: Node, actor: str = "cli") -> Node:
        self.conn.execute(
            "INSERT INTO nodes (id, case_id, type, label, description,"
            " occurred_at, approved) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                node.id,
                node.case_id,
                node.type.value,
                node.label,
                node.description,
                node.occurred_at.isoformat() if node.occurred_at else None,
                int(node.approved),
            ),
        )
        self._audit(
            node.case_id,
            actor,
            "node.added",
            {"node_id": node.id, "type": node.type.value},
        )
        self.conn.commit()
        return node

    def get_node(self, node_id: str) -> Node | None:
        row = self.conn.execute(
            "SELECT * FROM nodes WHERE id = ?", (node_id,)
        ).fetchone()
        return self._row_to_node(row) if row else None

    def list_nodes(self, case_id: str, type: str | None = None) -> list[Node]:
        q = "SELECT * FROM nodes WHERE case_id = ?"
        args: list = [case_id]
        if type:
            q += " AND type = ?"
            args.append(type)
        return [self._row_to_node(r) for r in self.conn.execute(q, args).fetchall()]

    @staticmethod
    def _row_to_node(row: sqlite3.Row) -> Node:
        d = dict(row)
        d["approved"] = bool(d["approved"])
        return Node(**d)

    def set_node_approved(self, node_id: str, approved: bool, actor: str = "engine"):
        node = self.get_node(node_id)
        self.conn.execute(
            "UPDATE nodes SET approved = ? WHERE id = ?", (int(approved), node_id)
        )
        if node:
            self._audit(
                node.case_id,
                actor,
                "node.approval_set",
                {"node_id": node_id, "approved": approved},
            )
        self.conn.commit()

    # -- relationships ---------------------------------------------------
    def add_relationship(self, rel: Relationship, actor: str = "cli") -> Relationship:
        self.conn.execute(
            "INSERT INTO relationships (id, case_id, source_id, target_id,"
            " rel_type, confidence, rationale, evidence_ids, validated,"
            " created_by) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                rel.id,
                rel.case_id,
                rel.source_id,
                rel.target_id,
                rel.rel_type.value,
                rel.confidence,
                rel.rationale,
                json.dumps(rel.evidence_ids),
                int(rel.validated),
                rel.created_by,
            ),
        )
        self._audit(
            rel.case_id,
            actor,
            "relationship.added",
            {
                "rel_id": rel.id,
                "type": rel.rel_type.value,
                "source": rel.source_id,
                "target": rel.target_id,
            },
        )
        self.conn.commit()
        return rel

    def list_relationships(self, case_id: str) -> list[Relationship]:
        rows = self.conn.execute(
            "SELECT * FROM relationships WHERE case_id = ?", (case_id,)
        )
        out = []
        for r in rows.fetchall():
            d = dict(r)
            d["evidence_ids"] = json.loads(d["evidence_ids"] or "[]")
            d["validated"] = bool(d["validated"])
            out.append(Relationship(**d))
        return out

    # -- evidence --------------------------------------------------------
    def add_evidence(self, ev: Evidence, actor: str = "cli") -> Evidence:
        self.conn.execute(
            "INSERT INTO evidence (id, case_id, title, source, collected_at,"
            " content_ref, reliability) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                ev.id,
                ev.case_id,
                ev.title,
                ev.source,
                ev.collected_at.isoformat(),
                ev.content_ref,
                ev.reliability,
            ),
        )
        self._audit(
            ev.case_id,
            actor,
            "evidence.added",
            {"evidence_id": ev.id, "source": ev.source},
        )
        self.conn.commit()
        return ev

    def list_evidence(self, case_id: str) -> list[Evidence]:
        return [
            Evidence(**dict(r))
            for r in self.conn.execute(
                "SELECT * FROM evidence WHERE case_id = ?", (case_id,)
            ).fetchall()
        ]

    def evidence_ids(self, case_id: str) -> set[str]:
        return {
            r["id"]
            for r in self.conn.execute(
                "SELECT id FROM evidence WHERE case_id = ?", (case_id,)
            )
        }

    # -- reviews ---------------------------------------------------------
    def record_review(self, review: Review, actor: str = "cli") -> Review:
        self.conn.execute(
            "INSERT INTO reviews (id, case_id, hypothesis_id, decision,"
            " reviewer, note, evidence_considered, decided_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                review.id,
                review.case_id,
                review.hypothesis_id,
                review.decision.value,
                review.reviewer,
                review.note,
                json.dumps(review.evidence_considered),
                review.decided_at.isoformat(),
            ),
        )
        self._audit(
            review.case_id,
            actor or review.reviewer,
            "review.recorded",
            {
                "review_id": review.id,
                "hypothesis_id": review.hypothesis_id,
                "decision": review.decision.value,
            },
        )
        self.conn.commit()
        return review

    def list_reviews(self, case_id: str) -> list[Review]:
        out = []
        for r in self.conn.execute(
            "SELECT * FROM reviews WHERE case_id = ?", (case_id,)
        ):
            d = dict(r)
            d["evidence_considered"] = json.loads(d["evidence_considered"] or "[]")
            out.append(Review(**d))
        return out

    # -- audit -----------------------------------------------------------
    def list_audit(self, case_id: str) -> list[AuditEvent]:
        return [
            AuditEvent(**dict(r))
            for r in self.conn.execute(
                "SELECT * FROM audit_events WHERE case_id = ? ORDER BY id", (case_id,)
            ).fetchall()
        ]

    # -- belief snapshots ------------------------------------------------
    def record_belief_snapshot(
        self,
        case_id: str,
        hypothesis_id: str,
        prior: float,
        posterior: float,
        observed: dict,
        do_intervention: dict,
        actor: str = "bayes",
    ):
        self.conn.execute(
            "INSERT INTO belief_snapshots (case_id, ts, actor, hypothesis_id,"
            " prior, posterior, observed, do_intervention)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                case_id,
                utcnow().isoformat(),
                actor,
                hypothesis_id,
                prior,
                posterior,
                json.dumps({k: bool(v) for k, v in observed.items()}),
                json.dumps({k: bool(v) for k, v in do_intervention.items()}),
            ),
        )
        self.conn.commit()

    def list_belief_snapshots(self, case_id: str) -> list[dict]:
        return [
            dict(r)
            for r in self.conn.execute(
                "SELECT * FROM belief_snapshots WHERE case_id = ? ORDER BY id",
                (case_id,),
            ).fetchall()
        ]

    def close(self):
        self.conn.close()
