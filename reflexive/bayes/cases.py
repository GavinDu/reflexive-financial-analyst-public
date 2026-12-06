"""Fusion glue: Bayesian mispricing -> investigated, audited case.

Every material edge becomes a *case* in the investigation engine:
  Issue     = "assumption X looks mispriced (edge_z)"
  Hypothesis A = "priced-in assumption is wrong; market reprices to posterior"
  Hypothesis B = "evidence is transient; priced-in assumption stands"
  Evidence  = the factor readings behind the posterior, as nodes
  Review    = the human gate before any position is sized

This gives every position a documented evidence chain and an explicit human
approval -- the same shape a compliance review demands.
"""

from __future__ import annotations

from datetime import UTC, datetime

from .investigate.engine import review_hypothesis
from .investigate.models import (
    Case,
    Evidence,
    Node,
    NodeType,
    Relationship,
    RelType,
    ReviewDecision,
)
from .investigate.store import Store


def open_mispricing_case(
    store: Store,
    assumption: str,
    label: str,
    edge_z: float,
    posterior: float,
    implied: float,
    evidence_notes: list,
    actor: str = "bayes",
) -> str:
    """Build an investigation case from one mispricing-report row.

    evidence_notes: list of (title, z_value) from the Bayes report.
    """
    day = datetime.now(UTC).strftime("%Y%m%d")
    cid = f"EDGE-{day}-{assumption.upper()[:6]}"
    if store.get_case(cid):
        return cid
    direction = "rich" if edge_z > 0 else "cheap"
    store.create_case(
        Case(
            id=cid,
            title=f"Assumption '{label}' looks {direction} (edge_z={edge_z:+.2f})",
            description=f"Market-implied: {implied}; Bayesian posterior: "
            f"{posterior}. HYP-A: assumption wrong, expect repricing. "
            f"HYP-B: evidence transient, assumption stands.",
        ),
        actor=actor,
    )

    store.add_node(
        Node(
            id=f"{cid}-ISS",
            case_id=cid,
            type=NodeType.ISSUE,
            label=f"Possible mispricing in '{label}'",
            description=f"edge_z={edge_z:+.2f}",
        ),
        actor=actor,
    )
    store.add_node(
        Node(
            id=f"{cid}-A",
            case_id=cid,
            type=NodeType.HYPOTHESIS,
            label="Priced-in assumption is wrong; market reprices toward posterior",
            description="Position for the repricing.",
        ),
        actor=actor,
    )
    store.add_node(
        Node(
            id=f"{cid}-B",
            case_id=cid,
            type=NodeType.HYPOTHESIS,
            label="Evidence is transient; priced-in assumption stands",
            description="No trade; the null hypothesis.",
        ),
        actor=actor,
    )

    for i, (title, z) in enumerate(evidence_notes):
        eid, oid = f"{cid}-EV{i + 1}", f"{cid}-OBS{i + 1}"
        store.add_evidence(
            Evidence(
                id=eid,
                case_id=cid,
                title=title,
                source="10-factor state",
                content_ref=f"factor://{title}",
                reliability=0.7,
            ),
            actor=actor,
        )
        store.add_node(
            Node(
                id=oid,
                case_id=cid,
                type=NodeType.OBSERVATION,
                label=f"{title}: z={z:+.2f}",
                description="Factor reading behind the posterior estimate",
            ),
            actor=actor,
        )
        store.add_relationship(
            Relationship(
                id=f"{cid}-R{i + 1}",
                case_id=cid,
                source_id=oid,
                target_id=f"{cid}-A",
                rel_type=RelType.SUPPORTS,
                confidence=round(min(0.9, 0.4 + 0.2 * abs(z)), 2),
                rationale="evidence direction agrees with posterior-vs-implied gap",
                evidence_ids=[eid],
            ),
            actor=actor,
        )
    # the null, retained: the implied read itself hasn't moved
    oid, eid = f"{cid}-OBS0", f"{cid}-EV0"
    store.add_evidence(
        Evidence(
            id=eid,
            case_id=cid,
            title=f"Implied {label} stable",
            source="market prices",
            content_ref="market://implied-prior",
            reliability=0.8,
        ),
        actor=actor,
    )
    store.add_node(
        Node(
            id=oid,
            case_id=cid,
            type=NodeType.OBSERVATION,
            label=f"Market-implied {label} has not repriced",
            description="The prior stands until the market moves it",
        ),
        actor=actor,
    )
    store.add_relationship(
        Relationship(
            id=f"{cid}-R0",
            case_id=cid,
            source_id=oid,
            target_id=f"{cid}-A",
            rel_type=RelType.CONTRADICTS,
            confidence=0.5,
            rationale="stable implied read contradicts the mispricing claim",
            evidence_ids=[eid],
        ),
        actor=actor,
    )
    store.add_relationship(
        Relationship(
            id=f"{cid}-RB",
            case_id=cid,
            source_id=oid,
            target_id=f"{cid}-B",
            rel_type=RelType.SUPPORTS,
            confidence=0.5,
            rationale="stable implied read supports the null",
            evidence_ids=[eid],
        ),
        actor=actor,
    )
    store.add_relationship(
        Relationship(
            id=f"{cid}-RI",
            case_id=cid,
            source_id=f"{cid}-ISS",
            target_id=f"{cid}-A",
            rel_type=RelType.LEADS_TO,
            confidence=0.9,
            rationale="issue under investigation",
            evidence_ids=[f"{cid}-EV0"],
        ),
        actor=actor,
    )
    return cid


def open_cases_for_report(
    store: Store, report, min_abs_edge_z: float = 1.0, actor: str = "bayes"
) -> list[str]:
    """Open one investigated case per material edge in a mispricing report."""
    cids = []
    for _, row in report.iterrows():
        if abs(row["edge_z"]) < min_abs_edge_z:
            continue
        cids.append(
            open_mispricing_case(
                store,
                row["assumption"],
                row["label"],
                row["edge_z"],
                row["posterior"],
                row["implied"],
                row["evidence_notes"],
                actor=actor,
            )
        )
    return cids


def approve_edge_case(
    store: Store, case_id: str, reviewer: str, note: str = ""
) -> bool:
    """Human gate: approve HYP-A (the mispricing hypothesis) for a case."""
    hyp_a = f"{case_id}-A"
    review_hypothesis(
        store, case_id, hyp_a, ReviewDecision.APPROVE, reviewer=reviewer, note=note
    )
    return True


def approved_edges(store: Store, case_ids: list[str]) -> list[dict]:
    """Cases whose mispricing hypothesis a human approved -> tradeable edges."""
    out = []
    for cid in case_ids:
        node = store.get_node(f"{cid}-A")
        if node and node.approved:
            case = store.get_case(cid)
            out.append({"case_id": cid, "title": case.title})
    return out
