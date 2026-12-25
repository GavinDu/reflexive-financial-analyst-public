"""The verdict: use or not, the preconditions, and the cases never to use it.

Inputs: the unconditional fate from ``papers.fates`` (same rule, deflated
Sharpe and Holm family as the daily paper run), the condition buckets, the
production comparisons, the digest's own stated conditions and failure
modes, and the grade of the evidence.

Decision, in order:

1. Ungrounded digest, sandbox violation, look-ahead, or evidence taken from
   the window an evolved spec was discovered on      -> ``reject``
2. Evidence grade ``synthetic``                      -> ``insufficient_evidence``
   (the run checks mechanics only; nothing about the market follows)
   A pretrained model behind the signal that may have been trained on any of
   the evidence days, or whose training cutoff is unknown
                                                     -> ``insufficient_evidence``
   (the error can go either way, so it neither passes nor fails; a spec that
   states no model is judged as before, and its verdict says so)
   From ``exploration/5`` on also news behind the signal that a model scored
   after the moment it counts from
3. Not enough holdout days                           -> ``insufficient_evidence``
4. The paper's own effect does not replicate         -> ``reject``
5. Fate INTEGRATE or KEEP_INDEPENDENT                -> ``candidate_for_approval``
   (only with ``post_publication_oos`` evidence; ``replication`` evidence
   caps this at ``keep_watching``). From ``exploration/3`` on a fake-skill check
   that failed, or was not run, turns it into ``keep_watching``
   (``with_skill_checks``). A made-up main book decides nothing here or in
   step 6: see ``stand_ins`` and docs/research/stand-ins.md. From
   ``exploration/4`` on a missing one doesn't either
6. No unconditional edge, but a tested bucket supports it, or it complements
   a production strategy                             -> ``evolve_and_retest``
   (an edge that only lives in some conditions usually looks cost-fragile
   or loss-making overall; the gated child faces the cost test on its own)
7. Edge gone at stressed cost, losing money, or redundant with the book
                                                     -> ``reject``
8. Otherwise                                         -> ``keep_watching``
   (shadow-track at zero capital; evidence keeps accumulating)

Preconditions (all must hold to run it):
* tested buckets that support it (``basis="tested"``);
* the spec's own gates and its data (``basis="structural"``);
* conditions the paper states (``basis="paper_declared"``), marked as not
  confirmed unless a tested bucket agrees.

Never-use cases (any one is enough to switch it off):
* tested buckets where it loses money (``tested``);
* failure modes the paper states (``paper_declared``);
* trading cost above the break-even cost, required data missing or stale,
  instruments outside the spec's universe, and running it alongside a
  production strategy it is redundant with (``structural`` / ``tested``).

Untested buckets are listed separately: the default for them is off. So are
buckets that look good but whose exposure could not be matched.

Every verdict on evidence carries the four fake-skill checks (``papers.skill``)
and how much of the evidence is clean of model training
(``research.model_training``). ``skill_checks.decides`` says whether the checks
could stop an approval; ``unconditional`` always holds the fate before them.

A verdict is analysis. ``live_effect`` and ``broker_execution_allowed`` are
always False, and ``candidate_for_approval`` only means it may be put to a
person through ``papers.approval``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer

from ..research.model_training import ModelExposure, NewsScoring
from ..research.papers.fates import Fate, FateRecommendation
from ..research.papers.skill import reasons_after_checks
from ..research.skill_contracts import SkillChecks
from ..research.stand_in_contracts import StandIn
from .compare import ProductionComparison
from .conditions import ConditionBucket
from .contracts import EvidenceKind, PaperDigest, StrategySpec
from .policy import ExplorationPolicy

Decision = Literal[
    "candidate_for_approval",
    "evolve_and_retest",
    "keep_watching",
    "reject",
    "insufficient_evidence",
]
Basis = Literal["tested", "paper_declared", "structural"]

_HARD_REJECT = {
    "UNGROUNDED_DIGEST",
    "SANDBOX_VIOLATION",
    "LOOKAHEAD_DETECTED",
    "EVALUATED_ON_DISCOVERY_DATA",
    "IN_SAMPLE_EVIDENCE",
    "RETURNS_DO_NOT_MATCH_SPEC",
    "OVERLAY_COMPARATOR_MISMATCH",
}


class VerdictCondition(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    variable: str
    relation: Literal["in", "not_in", "rule"]
    values: tuple[str, ...] = ()
    basis: Basis
    text: str
    confirmed_by_test: bool = False
    n_days: int | None = None


class ExplorationVerdict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    schema_version: Literal["rfa/exploration-verdict/1"] = "rfa/exploration-verdict/1"
    spec_id: str
    spec_sha256: str
    paper_keys: tuple[str, ...]
    digest_sha256: tuple[str, ...]
    candidate_returns_sha256: str
    evidence_grade: EvidenceKind
    evidence_first_date: str | None
    evidence_last_date: str | None
    n_days: int
    decision: Decision
    headline: str
    reason_codes: tuple[str, ...]
    unconditional: dict
    preconditions: tuple[VerdictCondition, ...]
    never_use: tuple[VerdictCondition, ...]
    untested: tuple[VerdictCondition, ...]
    production: tuple[ProductionComparison, ...]
    conditions: tuple[ConditionBucket, ...]
    policy_version: str
    decided_at: str
    requires_human_approval: bool
    # None on verdicts from before 2026-12-23, under exploration/1 and where no
    # evidence was judged.
    skill_checks: SkillChecks | None = None
    model_exposure: ModelExposure | None = None
    # Inputs that were filled in because nobody supplied them.
    stand_ins: tuple[StandIn, ...] = ()
    # Who scored the news behind the signal, when the returns say so.
    news_scoring: NewsScoring | None = None
    live_effect: Literal[False] = False
    broker_execution_allowed: Literal[False] = False
    research_visibility_only: Literal[True] = Field(default=True)

    @model_serializer(mode="wrap")
    def _dump(self, handler):
        out = handler(self)
        if not self.stand_ins:  # dumps, and hashes, as it did before this field
            out.pop("stand_ins", None)
        if self.news_scoring is None:
            out.pop("news_scoring", None)
        return out

    def sha256(self) -> str:
        body = self.model_dump(mode="json")
        if self.policy_version == "exploration/1":  # hashes as it did before these fields
            for b in body["conditions"]:
                b.pop("mean_exposure"), b.pop("baseline_scale")
        for name in ("skill_checks", "model_exposure"):  # absent = hashes as it did
            if body[name] is None:
                del body[name]
        raw = json.dumps(body, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()


def _paper_conditions(
    digests: Sequence[PaperDigest], spec: StrategySpec, buckets: Sequence[ConditionBucket]
) -> tuple[list[VerdictCondition], list[VerdictCondition]]:
    by_var: dict[str, dict[str, ConditionBucket]] = {}
    for b in buckets:
        by_var.setdefault(b.variable, {})[b.value] = b
    pre, never = [], []
    used = set(spec.concept_ids)
    for d in digests:
        for c in d.concepts:
            if c.concept_id not in used:
                continue
            for claim in c.stated_conditions:
                seen = by_var.get(claim.variable, {})
                target = (
                    claim.values if claim.relation == "in"
                    else tuple(v for v in seen if v not in claim.values and v != "unknown")
                )
                ok = bool(target) and all(
                    seen.get(v) is not None and seen[v].status == "supports" for v in target
                )
                pre.append(VerdictCondition(
                    variable=claim.variable, relation=claim.relation, values=claim.values,
                    basis="paper_declared", confirmed_by_test=ok,
                    text=f"{d.paper.key}: {claim.text}",
                ))
            for claim in c.stated_failure_modes:
                seen = by_var.get(claim.variable, {})
                target = claim.values if claim.relation == "in" else ()
                ok = bool(target) and all(
                    seen.get(v) is not None and seen[v].status == "harms" for v in target
                )
                never.append(VerdictCondition(
                    variable=claim.variable, relation=claim.relation, values=claim.values,
                    basis="paper_declared", confirmed_by_test=ok,
                    text=f"{d.paper.key}: {claim.text}",
                ))
    return pre, never


def _decide(
    fate: FateRecommendation,
    grade: EvidenceKind,
    buckets: Sequence[ConditionBucket],
    production: Sequence[ProductionComparison],
    early: Sequence[str],
    exposure: ModelExposure | None = None,
) -> tuple[Decision, list[str]]:
    reasons = list(dict.fromkeys([*early, *fate.reason_codes]))
    if _HARD_REJECT & set(reasons):
        return "reject", reasons
    unclean = exposure.reason_code if exposure is not None else None
    if unclean or "MODEL_CUTOFF_UNKNOWN" in reasons:
        return "insufficient_evidence", list(dict.fromkeys(
            [unclean or "MODEL_CUTOFF_UNKNOWN", *reasons]))
    if "NEWS_SCORED_AFTER_THE_FACT" in reasons:  # the fate rule read it (paper-fate/5)
        return "insufficient_evidence", reasons
    if grade == "synthetic":
        return "insufficient_evidence", ["SYNTHETIC_EVIDENCE", *reasons]
    if "INSUFFICIENT_HOLDOUT" in reasons:
        return "insufficient_evidence", reasons
    if "REPLICATION_FAILED" in reasons:
        return "reject", reasons
    if fate.fate in (Fate.INTEGRATE, Fate.KEEP_INDEPENDENT):
        if grade != "post_publication_oos":
            return "keep_watching", ["REPLICATION_ONLY", *reasons]
        return "candidate_for_approval", reasons
    if any(b.status == "supports" for b in buckets):
        return "evolve_and_retest", ["CONDITIONAL_EDGE_ONLY", *reasons]
    if any(c.relation == "complement" for c in production):
        return "evolve_and_retest", ["COMPLEMENTS_PRODUCTION", *reasons]
    if {"COST_FRAGILE", "BAD_PERFORMANCE", "REDUNDANT_WITH_MAIN"} & set(reasons):
        return "reject", reasons
    return "keep_watching", reasons


_HEADLINES = {
    "candidate_for_approval": "Has an edge on post-publication data; can be put to you for approval.",
    "evolve_and_retest": "No edge overall, but one appears under some conditions or next to a production strategy; worth a gated variant tested on later data.",
    "keep_watching": "No usable edge yet; keep tracking it at zero capital.",
    "reject": "Does not hold up; do not use.",
    "insufficient_evidence": "Not enough real evidence to judge it yet.",
}

_MADE_UP_BOOK = " The main book was made up, so what it adds to yours is not known."
_NO_BOOK = " There was no main book, so what it adds to yours is not known."

_STOPPED = ("Passed the return tests, but not every fake-skill check; keep tracking it at "
            "zero capital.")


def with_skill_checks(v: ExplorationVerdict, checks: SkillChecks) -> ExplorationVerdict:
    """Attach the checks and, where they decide, let them stop an approval."""
    update: dict = {"skill_checks": checks}
    if checks.decides and v.decision == "candidate_for_approval":
        update["reason_codes"] = reasons_after_checks(v.reason_codes, checks)
        if checks.would_change_decision:
            update |= {"decision": checks.decision_if_checks_decided, "headline": _STOPPED,
                       "requires_human_approval": False}
    return v.model_copy(update=update)


def build_verdict(
    *,
    spec: StrategySpec,
    digests: Sequence[PaperDigest],
    fate: FateRecommendation,
    candidate_returns_sha256: str,
    grade: EvidenceKind,
    dates: Sequence[str],
    buckets: Sequence[ConditionBucket],
    production: Sequence[ProductionComparison],
    policy: ExplorationPolicy,
    decided_at: str,
    early_reasons: Sequence[str] = (),
    exposure: ModelExposure | None = None,
    stand_ins: tuple[StandIn, ...] = (),
    news_scoring: NewsScoring | None = None,
) -> ExplorationVerdict:
    decision, reasons = _decide(fate, grade, buckets, production, early_reasons, exposure)
    if policy.version == "exploration/1" and exposure is not None and not exposure.reason_code:
        exposure = None  # keeps exploration/1 records as they were

    pre: list[VerdictCondition] = []
    never: list[VerdictCondition] = []
    untested: list[VerdictCondition] = []
    for b in buckets:
        if b.status == "supports":
            pre.append(VerdictCondition(
                variable=b.variable, relation="in", values=(b.value,), basis="tested",
                confirmed_by_test=True, n_days=b.n_days,
                text=f"Beats the baseline when {b.variable} is {b.value} ({b.n_days} sessions).",
            ))
        elif b.status == "unmatched":
            untested.append(VerdictCondition(
                variable=b.variable, relation="in", values=(b.value,), basis="tested",
                n_days=b.n_days,
                text=(f"Looks better when {b.variable} is {b.value}, but its exposure there "
                      "could not be matched, so holding more could explain it. Off by default."),
            ))
        elif b.status == "harms":
            never.append(VerdictCondition(
                variable=b.variable, relation="in", values=(b.value,), basis="tested",
                confirmed_by_test=True, n_days=b.n_days,
                text=f"Loses money when {b.variable} is {b.value} ({b.n_days} sessions).",
            ))
        elif b.status == "untested":
            untested.append(VerdictCondition(
                variable=b.variable, relation="in", values=(b.value,), basis="tested",
                n_days=b.n_days,
                text=(f"Not tested when {b.variable} is {b.value}: {b.n_days} sessions, "
                      f"{policy.min_bucket_days} needed. Off by default."),
            ))

    for g in spec.gates:
        pre.append(VerdictCondition(
            variable=g.variable, relation="in", values=g.values, basis="structural",
            text=f"Runs only while {g.variable} is one of {', '.join(g.values)}.",
        ))
    kinds = sorted({r.record_kind for r in spec.required_data})
    pre.append(VerdictCondition(
        variable="data", relation="rule", values=tuple(kinds), basis="structural",
        text=("Every required dataset (" + ", ".join(kinds) + ") is delivered point in "
              "time for the session; otherwise it does not run that session."),
    ))
    never.append(VerdictCondition(
        variable="data", relation="rule", values=tuple(kinds), basis="structural",
        text="Never on a session where a required dataset is missing, stale or revised after the fact.",
    ))
    never.append(VerdictCondition(
        variable="universe", relation="not_in", values=spec.universe, basis="structural",
        text="Never on instruments outside the spec's universe.",
    ))
    breakeven = (
        ((fate.metrics.get("cost_stress") or {}).get("breakeven_cost_bps"))
        if fate.metrics else None
    )
    if isinstance(breakeven, int | float) and math.isfinite(breakeven):
        never.append(VerdictCondition(
            variable="trading_cost_bps", relation="rule", values=(f"{breakeven:.2f}",),
            basis="tested", confirmed_by_test=True,
            text=(f"Never when the cost per unit traded exceeds {breakeven:.1f} bps; "
                  "above that its gross edge is gone."),
        ))
    for c in production:
        if c.relation == "redundant":
            never.append(VerdictCondition(
                variable="alongside", relation="in", values=(c.strategy_id,), basis="tested",
                confirmed_by_test=True, n_days=c.n_days,
                text=f"Not alongside {c.strategy_id}: same bet (correlation {c.corr:.2f}).",
            ))

    if grade != "post_publication_oos":
        # Tested items on synthetic or replication evidence say how the
        # machinery behaves, not how the market does.
        note = f" [{grade} evidence: not a finding about the market]"

        def _demote(items: list[VerdictCondition]) -> list[VerdictCondition]:
            return [
                c.model_copy(update={"confirmed_by_test": False, "text": c.text + note})
                if c.basis == "tested" else c
                for c in items
            ]
        pre, never, untested = _demote(pre), _demote(never), _demote(untested)

    paper_pre, paper_never = _paper_conditions(digests, spec, buckets)
    if grade != "post_publication_oos":
        paper_pre = [c.model_copy(update={"confirmed_by_test": False}) for c in paper_pre]
        paper_never = [c.model_copy(update={"confirmed_by_test": False}) for c in paper_never]
    pre += paper_pre
    never += paper_never

    unconditional = {
        "fate": fate.fate.value,
        "reason_codes": list(fate.reason_codes),
        "policy_version": fate.policy_version,
        "evidence_sha256": fate.evidence_sha256,
        **{k: fate.metrics.get(k) for k in (
            "n_days", "net_sharpe_annualized", "baseline_sharpe_annualized",
            "corr_with_main", "drawdown_main", "drawdown_blended",
            "p_standalone_holm", "p_incremental_holm",
            "value_main_final", "value_blended_final", "value_ratio_final",
            "p_overlay_holm", "overlay", "main_is_synthetic", "main_is_absent",
        ) if fate.metrics and k in fate.metrics},
        "deflated_sharpe": (fate.metrics or {}).get("deflated_sharpe"),
    }
    return ExplorationVerdict(
        spec_id=spec.spec_id,
        spec_sha256=spec.sha256(),
        paper_keys=spec.paper_keys,
        digest_sha256=tuple(d.sha256() for d in digests),
        candidate_returns_sha256=candidate_returns_sha256,
        evidence_grade=grade,
        evidence_first_date=dates[0] if dates else None,
        evidence_last_date=dates[-1] if dates else None,
        n_days=len(dates),
        decision=decision,
        headline=_HEADLINES[decision] + (
            _MADE_UP_BOOK if decision == "candidate_for_approval"
            and any(s.fills == "main_book" for s in stand_ins) else
            _NO_BOOK if decision == "candidate_for_approval"
            and fate.metrics.get("main_is_absent") else ""),
        reason_codes=tuple(reasons),
        unconditional=unconditional,
        preconditions=tuple(pre),
        never_use=tuple(never),
        untested=tuple(untested),
        production=tuple(production),
        conditions=tuple(buckets),
        policy_version=policy.version,
        decided_at=decided_at,
        requires_human_approval=decision == "candidate_for_approval",
        model_exposure=exposure,
        stand_ins=stand_ins,
        news_scoring=news_scoring,
    )
