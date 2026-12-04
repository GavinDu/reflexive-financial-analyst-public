"""Investigation and review workflow.

Two entry points:
  run_investigation -- proposer suggests links; rules decide what is stored.
  review_hypothesis -- human records a verdict on ONE hypothesis.

Safeguard (load-bearing): approving a hypothesis marks only that node as
approved, scoped to the evidence the reviewer listed. It never flips
relationship.validated flags and never cascades down the evidence chain.
"""
from __future__ import annotations

import itertools
import uuid

from .llm import Proposer
from .models import (NodeType, ProposedLink, Relationship, Review,
                     ReviewDecision)
from .rules import errors, validate_case
from .store import Store

_id = itertools.count(1)


def _rel_id(prefix: str = "REL") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:6].upper()}"


def run_investigation(store: Store, case_id: str, proposer: Proposer,
                      actor: str = "engine") -> dict:
    """Propose -> contract-validate -> rule-check -> store accepted links."""
    proposals = proposer.propose(case_id, store)
    nodes = {n.id for n in store.list_nodes(case_id)}
    ev_ids = store.evidence_ids(case_id)
    accepted, rejected = [], []

    for p in proposals:
        reasons = []
        if p.source_id not in nodes or p.target_id not in nodes:
            reasons.append("unknown node reference")
        if any(e not in ev_ids for e in p.evidence_ids):
            reasons.append("cites unknown evidence")
        if not p.evidence_ids:
            reasons.append("cites no evidence (R1)")
        if reasons:
            rejected.append({"proposal": p.model_dump(), "reasons": reasons})
            continue
        rel = Relationship(
            id=_rel_id(), case_id=case_id,
            source_id=p.source_id, target_id=p.target_id,
            rel_type=p.rel_type, confidence=p.confidence,
            rationale=p.rationale, evidence_ids=p.evidence_ids,
            validated=False, created_by=proposer.name,
        )
        store.add_relationship(rel, actor=actor)
        accepted.append(rel.id)

    remaining_errors = [v for v in errors(validate_case(store, case_id))]
    return {"proposed": len(proposals), "accepted": accepted,
            "rejected": rejected,
            "open_rule_errors": [v.__dict__ for v in remaining_errors]}


def review_hypothesis(store: Store, case_id: str, hypothesis_id: str,
                      decision: ReviewDecision | str, reviewer: str,
                      note: str = "",
                      evidence_considered: list[str] | None = None,
                      actor: str | None = None) -> Review:
    node = store.get_node(hypothesis_id)
    if node is None or node.type != NodeType.HYPOTHESIS:
        raise KeyError(f"{hypothesis_id} is not a hypothesis in {case_id}")
    if isinstance(decision, str):
        decision = ReviewDecision(decision)
    review = Review(
        id=f"REV-{uuid.uuid4().hex[:6].upper()}",
        case_id=case_id, hypothesis_id=hypothesis_id, decision=decision,
        reviewer=reviewer, note=note,
        evidence_considered=evidence_considered or [],
    )
    store.record_review(review, actor=actor or reviewer)
    # Scoped approval: this node only. The evidence chain is NOT marked proven.
    if decision == ReviewDecision.APPROVE:
        store.set_node_approved(hypothesis_id, True, actor=actor or reviewer)
    return review
