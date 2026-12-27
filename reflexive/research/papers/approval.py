"""Human approval gate for paper-pipeline fates. Enforced in code.

* DISCARD needs no approval: it only archives sandbox work.
* KEEP_INDEPENDENT and INTEGRATE open a review case bound to the SHA-256 of
  the recommendation (which itself carries the evidence hash).
* Only a permitted human reviewer (``ApproverPolicy``) can approve; the
  pipeline and other automated actors cannot.
* Only the latest review counts.
* From ``paper-fate/3`` on a recommendation must carry the answers of the fake-skill
  checks, none of them failed; one that skipped them cannot be authorised.
* ``authorize_fate`` is the single way to obtain an ``AuthorizedFate``; the
  object cannot be built directly. INTEGRATE goes one step further:
  ``integrate_into_main`` promotes the registry candidate with the same
  approval binding ``finalize_promotion`` writes, so
  ``Registry.promoted_features`` re-checks it on every read.

The pipeline module never imports this module's writing functions; a test
checks that statically.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from rfa_core import CORE_VERSION

from ...bayes.investigate.engine import review_hypothesis
from ...bayes.investigate.models import Case, Evidence, Node, NodeType, ReviewDecision
from ...bayes.investigate.store import Store
from ..approvals import ApproverPolicy, file_sha256, latest_review
from ..registry import Candidate, Registry, module_source_sha256
from .fates import CHECKED_VERSIONS, Fate, FateRecommendation

_TOKEN = object()


def case_id_for(rec: FateRecommendation) -> str:
    return f"FATE-{rec.candidate_id}-{rec.sha256()[:16]}"


def open_fate_review(
    rec: FateRecommendation, store: Store, actor: str = "paper-pipeline"
) -> str:
    """Open (or reuse) the review case for one recommendation."""
    if rec.fate == Fate.DISCARD:
        raise ValueError("discard recommendations need no approval")
    case_id = case_id_for(rec)
    if store.get_case(case_id):
        return case_id
    store.create_case(
        Case(
            id=case_id,
            title=f"Paper candidate {rec.candidate_id}: {rec.fate.value}",
            description=(
                f"Paper: {rec.paper_key}\n"
                f"Recommended fate: {rec.fate.value} ({', '.join(rec.reason_codes)})\n"
                f"Recommendation SHA-256: {rec.sha256()}\n"
                f"Evidence SHA-256: {rec.evidence_sha256}\n"
                "Approval applies to this exact recommendation only."
            ),
        ),
        actor=actor,
    )
    store.add_node(
        Node(id=f"{case_id}-HYP", case_id=case_id, type=NodeType.HYPOTHESIS,
             label=f"{rec.fate.value} {rec.candidate_id}"),
        actor=actor,
    )
    store.add_evidence(
        Evidence(id=f"{case_id}-REC", case_id=case_id,
                 title=f"recommendation {rec.sha256()}", source="paper-pipeline",
                 content_ref=rec.sha256(), reliability=0.9),
        actor=actor,
    )
    return case_id


def record_fate_review(
    rec: FateRecommendation,
    store: Store,
    decision: str,
    reviewer: str,
    policy: ApproverPolicy,
    note: str = "",
) -> None:
    """Record a human decision. APPROVE from a non-permitted reviewer is refused."""
    if ReviewDecision(decision) == ReviewDecision.APPROVE:
        policy.check_reviewer(reviewer)
    case_id = case_id_for(rec)
    if not store.get_case(case_id):
        raise KeyError(f"no review case {case_id}; open it first")
    review_hypothesis(
        store, case_id, f"{case_id}-HYP", ReviewDecision(decision),
        reviewer=reviewer, note=note, evidence_considered=[f"{case_id}-REC"],
        actor=reviewer,
    )


@dataclass(frozen=True)
class AuthorizedFate:
    candidate_id: str
    fate: Fate
    recommendation_sha256: str
    reviewer: str
    review_id: str
    case_id: str
    authorized_at: str
    _token: object = field(repr=False, compare=False, default=None)

    def __post_init__(self):
        if self._token is not _TOKEN:
            raise PermissionError("AuthorizedFate is only issued by authorize_fate")


def approval_problems(
    rec: FateRecommendation, store: Store, policy: ApproverPolicy
) -> list[str]:
    if rec.fate == Fate.DISCARD:
        return ["discard_needs_no_approval"]
    if rec.policy_version in CHECKED_VERSIONS:
        checks = rec.metrics.get("skill_checks") or {}
        answers = [checks.get(n) for n in ("no_change", "shuffled", "simplest")]
        if None in answers:
            return ["skill_checks_not_applied"]
        if "failed" in answers:
            return ["skill_check_failed"]
    case_id = case_id_for(rec)
    if not store.get_case(case_id):
        return ["review_case_missing"]
    last = latest_review(store.list_reviews(case_id))
    if last is None:
        return ["no_review"]
    if last.decision != ReviewDecision.APPROVE:
        return [f"latest_review_{last.decision.value}"]
    try:
        policy.check_reviewer(last.reviewer)
    except PermissionError:
        return ["reviewer_not_permitted"]
    return []


def authorize_fate(
    rec: FateRecommendation, store: Store, policy: ApproverPolicy
) -> AuthorizedFate:
    problems = approval_problems(rec, store, policy)
    if problems:
        raise PermissionError(f"fate not authorized: {problems}")
    case_id = case_id_for(rec)
    last = latest_review(store.list_reviews(case_id))
    return AuthorizedFate(
        candidate_id=rec.candidate_id,
        fate=rec.fate,
        recommendation_sha256=rec.sha256(),
        reviewer=last.reviewer,
        review_id=last.id,
        case_id=case_id,
        authorized_at=datetime.now(UTC).isoformat(),
        _token=_TOKEN,
    )


def integrate_into_main(
    rec: FateRecommendation,
    registry: Registry,
    store: Store,
    policy: ApproverPolicy,
) -> Candidate:
    """Promote an approved INTEGRATE recommendation into the live feature set."""
    if rec.fate != Fate.INTEGRATE:
        raise PermissionError("only an INTEGRATE recommendation can enter the main flow")
    if rec.metrics.get("main_is_synthetic"):  # an overlay judged beside a made-up book
        raise PermissionError("evidence with a made-up main book cannot enter the main flow")
    if rec.metrics.get("main_is_absent"):
        raise PermissionError("evidence without a main book cannot enter the main flow")
    auth = authorize_fate(rec, store, policy)
    cand = registry.get(rec.candidate_id)
    promoted = cand.after("integrate")
    if promoted is None or not cand.report_path:
        raise PermissionError(f"candidate {cand.id} has no evaluated report")
    report_sha = file_sha256(cand.report_path)
    if cand.report_sha256 and report_sha != cand.report_sha256:
        raise PermissionError("report changed after evaluation")
    report = json.loads(Path(cand.report_path).read_text())
    if (report.get("recommendation") or {}).get("sha256") != auth.recommendation_sha256:
        raise PermissionError("report does not carry the approved recommendation")
    evidence = report.get("evidence") or {}
    if evidence.get("evidence_kind") != "post_publication_oos" or not evidence.get(
        "lineage_sha256"
    ):
        # Synthetic calibration and in-sample replication are never a
        # real-market edge (#106), whatever a reviewer approved.
        raise PermissionError(
            "only post-publication out-of-sample evidence with lineage can enter main"
        )
    cand.approval = {
        "report_sha256": report_sha,
        "code_sha256": cand.code_sha256 or module_source_sha256(cand.target),
        "core_version": cand.core_version or CORE_VERSION,
        "reviewer": auth.reviewer,
        "review_id": auth.review_id,
        "case_id": auth.case_id,
        "approved_at": auth.authorized_at,
        "recommendation_sha256": auth.recommendation_sha256,
        "fate": auth.fate.value,
    }
    cand.case_id = auth.case_id
    cand.status = promoted
    registry.save(cand)
    return cand
