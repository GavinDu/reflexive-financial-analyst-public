"""Synthetic compliance case: trade-surveillance alert.

CASE-001 -- "Possible wash trading in XYZ Corp call options".
All persons, accounts and figures are fictional and generated for demo use.
"""

from __future__ import annotations

from datetime import UTC, datetime

from .engine import run_investigation
from .llm import DeterministicProposer
from .models import Case, Evidence, Node, NodeType, Relationship, RelType
from .store import Store


def _dt(y, m, d, hh=0, mm=0):
    return datetime(y, m, d, hh, mm, tzinfo=UTC)


def build_demo(store: Store, actor: str = "demo") -> str:
    if store.get_case("CASE-001"):
        return "CASE-001"  # idempotent: demo already built
    cid = "CASE-001"
    store.create_case(
        Case(
            id=cid,
            title="Possible wash trading -- XYZ Corp call options",
            description="Surveillance alert: matched buy/sell volume across two "
            "accounts with a common beneficial owner, minimal price "
            "impact. Competing hypotheses retained.",
        ),
        actor=actor,
    )

    nodes = [
        Node(
            id="ISS-001",
            case_id=cid,
            type=NodeType.ISSUE,
            label="Surveillance alert: suspected wash trading",
            description="XYZ Corp weekly call options, 12 sessions",
            occurred_at=_dt(2026, 9, 28),
        ),
        Node(
            id="OBS-001",
            case_id=cid,
            type=NodeType.OBSERVATION,
            label="Matched buy/sell volume across accounts A-101 and A-102",
            description="4,800 contracts bought by A-101 and sold by A-102 "
            "within 90 seconds, repeated over 12 sessions",
            occurred_at=_dt(2026, 9, 20),
        ),
        Node(
            id="OBS-002",
            case_id=cid,
            type=NodeType.OBSERVATION,
            label="Common beneficial owner for A-101 and A-102",
            description="KYC records link both accounts to the same "
            "beneficial owner entity",
            occurred_at=_dt(2026, 9, 21),
        ),
        Node(
            id="OBS-003",
            case_id=cid,
            type=NodeType.OBSERVATION,
            label="No net price impact; volume 3.2x the 30-day average",
            description="Elevated volume without directional price movement",
            occurred_at=_dt(2026, 9, 22),
        ),
        Node(
            id="OBS-004",
            case_id=cid,
            type=NodeType.OBSERVATION,
            label="A-101 is a registered market maker",
            description="Exchange membership records show A-101 holds "
            "market-maker status in XYZ options",
            occurred_at=_dt(2026, 9, 23),
        ),
        Node(
            id="OBS-005",
            case_id=cid,
            type=NodeType.OBSERVATION,
            label="No collusive communications found in reviewed channels",
            description="E-comms surveillance review of both desks found no "
            "coordination language",
            occurred_at=_dt(2026, 9, 25),
        ),
        Node(
            id="HYP-001",
            case_id=cid,
            type=NodeType.HYPOTHESIS,
            label="Wash trading to inflate volume / create false activity",
            description="Accounts traded with each other without change in "
            "beneficial ownership to manufacture volume",
        ),
        Node(
            id="HYP-002",
            case_id=cid,
            type=NodeType.HYPOTHESIS,
            label="Legitimate market-making and delta hedging",
            description="Two-way flow is consistent with a registered market "
            "maker hedging inventory",
        ),
    ]
    for n in nodes:
        store.add_node(n, actor=actor)

    evidence = [
        Evidence(
            id="EV-001",
            case_id=cid,
            title="Trade blotter extract",
            source="surveillance blotter",
            content_ref="blotter://xyz-calls/2026-09-01..28",
            reliability=0.9,
        ),
        Evidence(
            id="EV-002",
            case_id=cid,
            title="Account ownership records",
            source="onboarding / KYC",
            content_ref="kyc://accounts/A-101,A-102",
            reliability=0.85,
        ),
        Evidence(
            id="EV-003",
            case_id=cid,
            title="Market-maker registration",
            source="exchange membership",
            content_ref="exchange://members/A-101",
            reliability=0.95,
        ),
        Evidence(
            id="EV-004",
            case_id=cid,
            title="E-comms review summary",
            source="e-comms surveillance",
            content_ref="ecomms://review/2026-09-25",
            reliability=0.6,
        ),
    ]
    for e in evidence:
        store.add_evidence(e, actor=actor)

    rels = [
        # issue -> observations
        ("R-ISS-1", "ISS-001", "OBS-001", RelType.LEADS_TO, 0.9, ["EV-001"]),
        ("R-ISS-2", "ISS-001", "OBS-002", RelType.LEADS_TO, 0.8, ["EV-002"]),
        ("R-ISS-3", "ISS-001", "OBS-003", RelType.LEADS_TO, 0.8, ["EV-001"]),
        ("R-ISS-4", "ISS-001", "OBS-004", RelType.LEADS_TO, 0.7, ["EV-003"]),
        # wash-trading hypothesis
        ("R-101", "OBS-001", "HYP-001", RelType.SUPPORTS, 0.8, ["EV-001"]),
        ("R-102", "OBS-002", "HYP-001", RelType.SUPPORTS, 0.75, ["EV-002"]),
        ("R-103", "OBS-003", "HYP-001", RelType.SUPPORTS, 0.55, ["EV-001"]),
        ("R-104", "OBS-004", "HYP-001", RelType.CONTRADICTS, 0.6, ["EV-003"]),
        ("R-105", "OBS-005", "HYP-001", RelType.CONTRADICTS, 0.4, ["EV-004"]),
        # market-making hypothesis
        ("R-201", "OBS-004", "HYP-002", RelType.SUPPORTS, 0.7, ["EV-003"]),
        ("R-202", "OBS-003", "HYP-002", RelType.SUPPORTS, 0.5, ["EV-001"]),
        ("R-203", "OBS-005", "HYP-002", RelType.SUPPORTS, 0.45, ["EV-004"]),
    ]
    for rid, s, t, rt, conf, evs in rels:
        store.add_relationship(
            Relationship(
                id=rid,
                case_id=cid,
                source_id=s,
                target_id=t,
                rel_type=rt,
                confidence=conf,
                rationale="curated demo link",
                evidence_ids=evs,
                validated=False,
                created_by="demo",
            ),
            actor=actor,
        )
    return cid


def build_demo_with_proposer(store: Store) -> dict:
    """Build the demo case, then let the deterministic proposer extend it."""
    cid = build_demo(store)
    return {"case_id": cid, **run_investigation(store, cid, DeterministicProposer())}
