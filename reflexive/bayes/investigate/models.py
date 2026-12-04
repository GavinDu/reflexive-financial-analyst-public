"""Pydantic contracts for the local causal investigator.

Everything crossing a boundary (CLI input, proposer output, stored rows) is
validated here. LLM/proposer output is treated as untrusted input and must
parse through these models before it touches the store.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class NodeType(str, Enum):
    ISSUE = "issue"            # the alert / problem under investigation
    OBSERVATION = "observation"  # something actually observed
    HYPOTHESIS = "hypothesis"    # a proposed explanation
    EVIDENCE = "evidence"        # a source backing or challenging a claim


class RelType(str, Enum):
    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    CAUSES = "causes"
    LEADS_TO = "leads_to"


class ReviewDecision(str, Enum):
    APPROVE = "approve"
    REJECT = "reject"
    MORE_EVIDENCE = "more-evidence"


class Case(BaseModel):
    id: str
    title: str
    description: str = ""
    status: str = "open"
    created_at: datetime = Field(default_factory=utcnow)


class Node(BaseModel):
    id: str
    case_id: str
    type: NodeType
    label: str
    description: str = ""
    occurred_at: Optional[datetime] = None
    # Set ONLY by an explicit human review of THIS node. Never cascades.
    approved: bool = False


class Relationship(BaseModel):
    id: str
    case_id: str
    source_id: str
    target_id: str
    rel_type: RelType
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    validated: bool = False
    created_by: str = "human"


class Evidence(BaseModel):
    id: str
    case_id: str
    title: str
    source: str
    collected_at: datetime = Field(default_factory=utcnow)
    # Pointer to the underlying record, not the raw sensitive content.
    content_ref: str = ""
    reliability: float = Field(default=0.5, ge=0.0, le=1.0)


class Review(BaseModel):
    id: str
    case_id: str
    hypothesis_id: str
    decision: ReviewDecision
    reviewer: str
    note: str = ""
    # The exact evidence the reviewer considered: approval is scoped to this.
    evidence_considered: list[str] = Field(default_factory=list)
    decided_at: datetime = Field(default_factory=utcnow)


class AuditEvent(BaseModel):
    id: Optional[int] = None
    case_id: str
    ts: datetime = Field(default_factory=utcnow)
    actor: str
    action: str
    details: str = ""  # JSON string


class ProposedLink(BaseModel):
    """Structured output contract for LLM/proposer adapters (untrusted)."""
    source_id: str
    target_id: str
    rel_type: RelType
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
