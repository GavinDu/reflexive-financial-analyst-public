"""Daily paper-driven research run. Produces recommendations, never live changes.

One run:

1. Screen the day's ideas (intake.screen_ideas), skipping ideas already in
   the trial ledger.
2. For each selected idea, build a sandbox candidate (injected builder) and
   check it statically (sandbox.check_target). A failing candidate is
   discarded without being run.
3. Register the candidate (append-only trial ledger) and evaluate it on
   post-publication data (injected evaluator returning an EvidenceBundle).
   Data access lives in the evaluator, so this module has no data-layer
   dependency.
4. Assess every candidate, Holm-adjust across the day's family, decide fates.
   Then run the four fake-skill checks (``skill``) on each fate. They are
   written into the candidate's report. From ``paper-fate/3`` on they can turn an
   approval into DISCARD; under earlier versions they change no fate.
5. Write each candidate's frozen report (with the recommendation and its
   hash) and an append-only run manifest.

This module does not import the approval writers and never sets a
candidate to 'promoted'; tests/test_paper_pipeline.py checks that
statically. Moving anything into the live flow requires
papers.approval.integrate_into_main with a human APPROVE.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime

from rfa_core import CORE_VERSION
from rfa_core import native as _native

from ..model_training import model_exposure
from ..registry import Candidate, Registry, module_source_sha256
from ..selection_bias import trial_sharpe_variance
from ..skill_contracts import SkillChecks
from .errors import EvaluationRejected
from .fates import (
    Assessment,
    EvidenceBundle,
    Fate,
    FatePolicy,
    FateRecommendation,
    assess,
    decide_family,
)
from .intake import IdeaSpec, ScreenPolicy, screen_ideas
from .sandbox import check_target
from .skill import apply_checks, run_skill_checks


@dataclass(frozen=True)
class CandidateBuild:
    name: str
    target: str  # must live under reflexive.research.sandbox_candidates
    params: dict


@dataclass(frozen=True)
class DailyRunResult:
    run_id: str
    asof: str
    screened: list
    recommendations: list[FateRecommendation]
    manifest_sha256: str
    live_effect: bool = False
    # Behind each evaluated candidate's fate, by candidate id; ``decides`` says
    # whether the fate policy read them.
    skill_checks: dict[str, SkillChecks] = field(default_factory=dict)


def _sandbox_discard(cid: str, paper_key: str, problems: list[str], now: str,
                     *, lead: str = "SANDBOX_VIOLATION",
                     policy_version: str = "sandbox-check/1"):
    return FateRecommendation(
        candidate_id=cid,
        paper_key=paper_key,
        fate=Fate.DISCARD,
        reason_codes=tuple(dict.fromkeys((lead, *problems))),
        metrics={},
        policy_version=policy_version,
        evidence_sha256="",
        recommended_at=now,
        requires_human_approval=False,
    )


def run_daily(
    *,
    asof: date,
    ideas: Iterable[IdeaSpec],
    available_datasets: Iterable[str],
    registry: Registry,
    build_candidate: Callable[[IdeaSpec], CandidateBuild],
    evaluate: Callable[[Candidate, IdeaSpec], EvidenceBundle],
    screen_policy: ScreenPolicy | None = None,
    fate_policy: FatePolicy | None = None,
    now: str | None = None,
) -> DailyRunResult:
    now = now or datetime.now(UTC).isoformat()
    fate_policy = fate_policy or FatePolicy()
    ideas = list(ideas)
    seen = {
        e.get("idea_fingerprint")
        for e in registry.trial_events()
        if e.get("event") == "registered" and e.get("idea_fingerprint")
    }
    screened = screen_ideas(
        ideas, asof=asof, available_datasets=available_datasets,
        seen_fingerprints=seen, policy=screen_policy,
    )
    selected = [i for i, r in zip(ideas, screened, strict=True) if r.selected]

    pending: list[tuple[Candidate, EvidenceBundle, IdeaSpec]] = []
    early: list[tuple[Candidate, FateRecommendation]] = []
    for idea in selected:
        build = build_candidate(idea)
        cand = registry.register(
            name=build.name, kind="strategy", target=build.target,
            params=dict(build.params),
            description=f"From {idea.paper.key}: {idea.idea_summary[:200]}",
            paper_key=idea.paper.key, idea_fingerprint=idea.fingerprint(),
        )
        problems = check_target(build.target)
        if problems:
            early.append((cand, _sandbox_discard(cand.id, idea.paper.key, problems, now)))
            continue
        cand.code_sha256 = module_source_sha256(build.target)
        cand.core_version = CORE_VERSION
        try:
            ev = evaluate(cand, idea)
        except EvaluationRejected as exc:
            codes = list(exc.reason_codes) or ["EVALUATION_REJECTED"]
            early.append((cand, _sandbox_discard(
                cand.id, idea.paper.key, codes[1:], now, lead=codes[0],
                policy_version="evaluation-check/1")))
            continue
        if ev.candidate_id != cand.id or ev.paper_key != idea.paper.key:
            raise ValueError("evaluator returned evidence for a different candidate")
        if ev.holdout_start < idea.paper.holdout_start().isoformat():
            raise ValueError("evaluator used data from inside the paper's own sample")
        if ev.holdout_start < idea.holdout_start().isoformat():
            raise ValueError("evaluator used data that a model behind the signal "
                             "may have been trained on")
        pending.append((cand, ev, idea))

    n_trials = max(registry.trial_count(), 1)
    prior = registry.trial_sharpes()
    assessed: list[tuple[Candidate, Assessment, EvidenceBundle]] = []
    variances: list[float] = []
    for cand, ev, _ in pending:
        var = trial_sharpe_variance(prior, max(len(ev.dates), 2))
        variances.append(var)
        assessed.append((cand, assess(ev, n_trials=n_trials,
                                      trial_sharpe_variance=var, policy=fate_policy), ev))
    recs = decide_family([a for _, a, _ in assessed], policy=fate_policy, now=now)
    family = sum(1 for _, a, _ in assessed if a.p_overlay is None)

    out: list[FateRecommendation] = []
    skill: dict[str, SkillChecks] = {}
    for (cand, a, ev), (_, _, idea), rec, var in zip(
            assessed, pending, recs, variances, strict=True):
        skill[cand.id] = run_skill_checks(
            decision=rec.fate.value, approving=rec.fate != Fate.DISCARD,
            otherwise=Fate.DISCARD.value, dates=ev.dates, gross=ev.gross,
            turnover=ev.turnover, baseline=ev.baseline, cost_bps=ev.cost_bps,
            n_trials=n_trials, trial_sharpe_variance=var, family_size=family,
            fate_policy=fate_policy, panel=ev.skill_panel, overlay=a.p_overlay is not None,
        )
        rec = apply_checks(rec, skill[cand.id])
        _write(registry, cand, rec, extra={
            "skill_checks": skill[cand.id].model_dump(mode="json"),
            "model_exposure": model_exposure(
                idea.models, ev.dates, needs_model=idea.method_kind == "llm",
            ).model_dump(mode="json"),
            "evidence": {
            "sha256": ev.sha256(), "holdout_start": ev.holdout_start,
            "n_days": len(ev.dates), "data_panel_sha256": ev.data_panel_sha256,
            "data_vintage_asof": ev.data_vintage_asof,
            "evidence_kind": ev.evidence_kind,
            "lineage_sha256": ev.lineage_sha256},
            **({"news_scoring": ev.news_scoring.model_dump(mode="json")}
               if ev.news_scoring is not None else {})})
        sr = (a.metrics.get("deflated_sharpe") or {}).get("sharpe")
        registry.append_trial_event({"event": "evaluated", "candidate_id": cand.id,
                                     "engine": "paper-evidence", "sharpe": sr,
                                     "report_sha256": cand.report_sha256})
        out.append(rec)
    for cand, rec in early:
        _write(registry, cand, rec, extra={})
        out.append(rec)

    manifest = {
        "schema": "rfa/paper-run/1",
        "asof": asof.isoformat(),
        "run_at": now,
        "screen_policy": (screen_policy or ScreenPolicy()).model_dump(mode="json"),
        "fate_policy": fate_policy.model_dump(mode="json"),
        "screened": [r.model_dump(mode="json") for r in screened],
        "recommendations": [
            {"candidate_id": r.candidate_id, "fate": r.fate.value,
             "sha256": r.sha256(), "reasons": list(r.reason_codes)}
            for r in out
        ],
        "trial_count": registry.trial_count(),
        "live_effect": False,
    }
    body = json.dumps(manifest, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(body.encode()).hexdigest()
    run_id = f"RUN-{asof.strftime('%Y%m%d')}-{digest[:12]}"
    runs = registry.root / "paper_runs.jsonl"
    with runs.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"run_id": run_id, "sha256": digest, **manifest},
                            sort_keys=True, default=str) + "\n")
    return DailyRunResult(run_id=run_id, asof=asof.isoformat(), screened=screened,
                          recommendations=out, manifest_sha256=digest, skill_checks=skill)


def _write(registry: Registry, cand: Candidate, rec: FateRecommendation, extra: dict):
    report = {
        "candidate_id": cand.id,
        "candidate_name": cand.name,
        "target": cand.target,
        "params": cand.params,
        "paper_key": cand.paper_key,
        "idea_fingerprint": cand.idea_fingerprint,
        "code_sha256": cand.code_sha256,
        "params_sha256": cand.params_sha256,
        "recommendation": {**rec.model_dump(mode="json"), "sha256": rec.sha256()},
        "research_visibility_only": True,
        "broker_execution_allowed": False,
        "live_effect": False,
        **extra,
    }
    registry.write_report(cand, report)
    cand.status = _native.next_status(
        cand.status, "discard" if rec.fate == Fate.DISCARD else "backtest")
    registry.save(cand)
