"""Deterministic validation rules for a case.

Rules return violations; nothing here mutates the store. Severity "error"
blocks auto-acceptance of proposed links; "info" flags items for human review.
Contradictions are never deleted -- they are retained and surfaced.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import NodeType, RelType
from .store import Store


@dataclass
class Violation:
    code: str
    severity: str  # "error" or "info"
    message: str
    ref_id: str = ""


def validate_case(store: Store, case_id: str) -> list[Violation]:
    v: list[Violation] = []
    nodes = {n.id: n for n in store.list_nodes(case_id)}
    rels = store.list_relationships(case_id)
    ev_ids = store.evidence_ids(case_id)

    # R1: every relationship must cite at least one known evidence item.
    for r in rels:
        if not r.evidence_ids:
            v.append(Violation("R1", "error", "relationship cites no evidence", r.id))
        for eid in r.evidence_ids:
            if eid not in ev_ids:
                v.append(
                    Violation("R1", "error", f"cites unknown evidence {eid}", r.id)
                )

    # R2: every hypothesis needs at least one SUPPORTS link.
    hyps = [n for n in nodes.values() if n.type == NodeType.HYPOTHESIS]
    supported = {r.target_id for r in rels if r.rel_type == RelType.SUPPORTS}
    for h in hyps:
        if h.id not in supported:
            v.append(
                Violation("R2", "error", "hypothesis has no supporting link", h.id)
            )

    # R3: temporal order -- a CAUSES source must not postdate its target.
    for r in rels:
        if r.rel_type != RelType.CAUSES:
            continue
        s, t = nodes.get(r.source_id), nodes.get(r.target_id)
        if (
            s
            and t
            and s.occurred_at
            and t.occurred_at
            and s.occurred_at > t.occurred_at
        ):
                v.append(
                    Violation("R3", "error", "cause occurs after its effect", r.id)
                )

    # R4: dangling references.
    for r in rels:
        for end in (r.source_id, r.target_id):
            if end not in nodes:
                v.append(
                    Violation("R4", "error", f"dangling node reference {end}", r.id)
                )

    # R5: contested hypotheses need human review (info, never auto-resolved).
    contra_targets = {r.target_id for r in rels if r.rel_type == RelType.CONTRADICTS}
    for h in hyps:
        if h.id in supported and h.id in contra_targets and not h.approved:
            v.append(
                Violation(
                    "R5",
                    "info",
                    "hypothesis is contested: support and contradict"
                    " evidence both present -- needs human review",
                    h.id,
                )
            )
    return v


def errors(violations: list[Violation]) -> list[Violation]:
    return [x for x in violations if x.severity == "error"]
