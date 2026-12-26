"""One exploration run: specs in, verdicts and evolution proposals out.

For each spec:

1. Its papers' digests must be grounded in the text that was read, and its
   concepts must be in those digests (``grounding``).
2. Its signal code must pass the sandbox's static check, as in the daily
   paper run.
3. ``run_backtest(spec)`` is YOUR backtest flow, injected. It returns a
   ``StrategyReturns`` that names this spec's hash. This module never loads
   data; the flow decides where prices, news and holdings come from and says
   so through ``evidence_kind`` and the digests.
4. The evidence must be out of sample: on or after the paper's holdout start
   (unless it is labelled ``replication``), and for an evolved spec strictly
   after the window it was discovered on.
5. The candidate, its baseline and the production book go on one
   calendar. The baseline should match the candidate's net exposure (cash
   for a market-neutral spec), so it may be given per spec. The
   unconditional fate uses ``papers.fates`` with the trial budget (prior
   trials plus this run's specs) and Holm across the run. A spec given an
   entry in ``overlay_comparators`` is judged as a risk overlay against that
   series (the same book under the sizing it would replace; from paper-fate/2).
6. Conditions and production comparisons, then the verdict, then bounded
   evolution proposals.
7. The four fake-skill checks (``papers.skill``) run on every verdict on
   evidence. Three of them need the positions your flow held, passed in
   ``skill_panels``; without them they read "not run". From ``exploration/3`` on
   an approval becomes ``keep_watching`` when one of the three failed or, unless
   ``FatePolicy.check_not_run`` says otherwise, was not run. From
   ``exploration/6`` on they also read "not run" when the returns report less
   trading than those positions need (docs/research/reported-trading.md).

A baseline or a production book you did not supply can be filled in with
``stand_ins`` (docs/research/stand-ins.md). A made-up book decides nothing, and
every verdict lists what was filled (``ExplorationVerdict.stand_ins``). With no
production book and no stand-in there is nothing to compare with, so from
``exploration/4`` on the missing book decides nothing either: a strategy with an
edge of its own is kept independent (docs/research/no-main-book.md).

A pretrained model that a spec names (``StrategySpec.models``) must have been
trained before the evidence starts; see ``research.model_training``. Returns can
say who scored the news behind them (``StrategyReturns.news_scoring``); from
``exploration/5`` on, news that a model scored after the fact gives
``insufficient_evidence`` (docs/research/news-sources-and-scoring.md).

Nothing here changes production. A ``candidate_for_approval`` verdict only
means the spec may be registered and put to a person through
``papers.approval``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict

from ..research.model_training import model_exposure
from ..research.papers.errors import EvaluationRejected
from ..research.papers.fates import (
    EvidenceBundle,
    Fate,
    FateRecommendation,
    OverlayComparator,
    assess,
    decide_family,
)
from ..research.papers.sandbox import check_target
from ..research.papers.skill import run_skill_checks
from ..research.selection_bias import trial_sharpe_variance
from ..research.skill_contracts import SkillPanel, SkillPolicy
from ..research.stand_in_contracts import StandIn, StandIns
from ._align import Aligned, align
from .compare import compare_with_production
from .conditions import analyse_conditions
from .contracts import (
    ConditionSeries,
    PaperDigest,
    ProductionStrategy,
    StrategyReturns,
    StrategySpec,
)
from .evolution import EvolutionProposal, propose
from .grounding import check_grounding
from .policy import EvolutionPolicy, ExplorationPolicy
from .stand_ins import (
    adds_up,
    baseline_from_positions,
    baseline_note,
    book_note,
    synthetic_book,
    unlisted_instruments,
)
from .verdict import ExplorationVerdict, build_verdict, with_skill_checks


class BacktestRunner(Protocol):
    """Your backtest flow: build the spec's signal on your data and return its series."""

    def __call__(self, spec: StrategySpec, /) -> StrategyReturns: ...


class ExplorationReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    schema_version: Literal["rfa/exploration-run/1"] = "rfa/exploration-run/1"
    run_id: str
    asof: str
    run_at: str
    policy: dict
    evolution_policy: dict
    trial_count_before: int
    trial_count_after: int
    verdicts: tuple[ExplorationVerdict, ...]
    proposals: tuple[EvolutionProposal, ...]
    manifest_sha256: str
    live_effect: Literal[False] = False


@dataclass
class _Work:
    spec: StrategySpec
    digests: list[PaperDigest]
    early: list[str]
    returns: StrategyReturns | None = None
    aligned: Aligned | None = None
    evidence: EvidenceBundle | None = None
    stand_ins: tuple[StandIn, ...] = ()


def _early_fate(spec: StrategySpec, codes: list[str], now: str) -> FateRecommendation:
    return FateRecommendation(
        candidate_id=spec.spec_id, paper_key=spec.paper_keys[0], fate=Fate.DISCARD,
        reason_codes=tuple(dict.fromkeys(codes)), metrics={},
        policy_version="exploration-check/1", evidence_sha256="",
        recommended_at=now, requires_human_approval=False,
    )


def _prepare(
    spec: StrategySpec,
    digests: Mapping[str, PaperDigest],
    paper_texts: Mapping[str, str],
) -> _Work:
    own: list[PaperDigest] = []
    early: list[str] = []
    for key in spec.paper_keys:
        d = digests.get(key)
        if d is None or key not in paper_texts:
            early += ["UNGROUNDED_DIGEST", f"NO_DIGEST_OR_TEXT:{key}"]
            continue
        problems = check_grounding(d, paper_texts[key])
        if problems:
            early += ["UNGROUNDED_DIGEST", *problems]
        own.append(d)
    known = {c.concept_id for d in own for c in d.concepts}
    missing = [c for c in spec.concept_ids if c not in known]
    if missing and "UNGROUNDED_DIGEST" not in early:
        early += ["UNGROUNDED_DIGEST", *(f"CONCEPT_NOT_IN_DIGEST:{c}" for c in missing)]
    if not early:
        problems = check_target(spec.signal_target)
        if problems:
            early += ["SANDBOX_VIOLATION", *problems]
    return _Work(spec=spec, digests=own, early=early)


def _evidence(w: _Work, baseline: StrategyReturns,
              production: Sequence[ProductionStrategy],
              comparator: StrategyReturns | None = None, *,
              mark_absent_book: bool = True) -> None:
    spec, r = w.spec, w.returns
    assert r is not None
    if r.role != "candidate" or r.strategy_id != spec.spec_id or r.spec_sha256 != spec.sha256():
        w.early.append("RETURNS_DO_NOT_MATCH_SPEC")
        return
    through = spec.lineage.discovered_through
    if through is not None and r.dates and r.dates[0] <= through:
        w.early.append("EVALUATED_ON_DISCOVERY_DATA")
        return
    holdout = max(d.paper.holdout_start() for d in w.digests).isoformat()
    if r.evidence_kind != "replication" and r.dates and r.dates[0] < holdout:
        w.early.append("IN_SAMPLE_EVIDENCE")
        return
    if comparator is not None and (
        comparator.cost_bps != r.cost_bps or comparator.evidence_kind != r.evidence_kind
    ):
        w.early.append("OVERLAY_COMPARATOR_MISMATCH")
        return
    al = align(r, baseline, production, comparator)
    w.aligned = al
    start = (al.dates[0] if al.dates else holdout) if r.evidence_kind == "replication" else holdout
    w.evidence = EvidenceBundle(
        candidate_id=spec.spec_id,
        paper_key=spec.paper_keys[0],
        holdout_start=start,
        dates=al.dates,
        gross=tuple(float(x) for x in al.gross),
        turnover=tuple(float(x) for x in al.turnover),
        baseline=tuple(float(x) for x in al.baseline),
        main=tuple(float(x) for x in al.book),
        claimed_sign=1,
        cost_bps=r.cost_bps,
        data_panel_sha256=r.data_panel_sha256,
        evidence_kind=r.evidence_kind,
        lineage_sha256=r.lineage_sha256,
        main_is_synthetic=any(p.synthetic for p in production),
        main_is_absent=mark_absent_book and not production,
        news_scoring=r.news_scoring,
        overlay_comparator=(
            None if comparator is None else OverlayComparator(
                name=comparator.strategy_id,
                gross=tuple(float(x) for x in al.comparator_gross),
                turnover=tuple(float(x) for x in al.comparator_turnover),
            )
        ),
    )


def explore(
    *,
    asof: date,
    specs: Sequence[StrategySpec],
    digests: Mapping[str, PaperDigest],
    paper_texts: Mapping[str, str],
    run_backtest: BacktestRunner,
    baseline: StrategyReturns | Mapping[str, StrategyReturns] | None = None,
    production: Sequence[ProductionStrategy] = (),
    conditions: Sequence[ConditionSeries] = (),
    prior_trial_count: int = 0,
    prior_trial_sharpes: Sequence[float] = (),
    library: Sequence[PaperDigest] = (),
    overlay_comparators: Mapping[str, StrategyReturns] | None = None,
    policy: ExplorationPolicy | None = None,
    evolution_policy: EvolutionPolicy | None = None,
    now: str | None = None,
    skill_panels: Mapping[str, SkillPanel] | None = None,
    skill_policy: SkillPolicy | None = None,
    stand_ins: StandIns | None = None,
) -> ExplorationReport:
    policy = policy or ExplorationPolicy()
    evolution_policy = evolution_policy or EvolutionPolicy()
    now = now or datetime.now(UTC).isoformat()
    baselines = (
        {s.spec_id: baseline for s in specs} if isinstance(baseline, StrategyReturns)
        else dict(baseline or {})
    )
    missing = [s.spec_id for s in specs if s.spec_id not in baselines]
    if missing and stand_ins is None:
        raise ValueError(f"no baseline for specs: {missing}")
    if any(b.role != "baseline" for b in baselines.values()):
        raise ValueError("baseline returns must have role 'baseline'")
    comparators = dict(overlay_comparators or {})
    if any(c.role != "baseline" for c in comparators.values()):
        raise ValueError("overlay comparator returns must have role 'baseline'")
    ids = [s.spec_id for s in specs]
    if len(ids) != len(set(ids)):
        raise ValueError("spec ids must be unique within a run")
    unknown = sorted(set(comparators) - set(ids))
    if unknown:
        raise ValueError(f"overlay comparators for unknown specs: {unknown}")
    panels = dict(skill_panels or {})
    for s in specs:
        p = panels.get(s.spec_id)
        if p is not None and (p.strategy_id != s.spec_id or p.spec_sha256 != s.sha256()):
            raise ValueError(f"the skill panel for {s.spec_id} was built from another spec")
    if unknown := sorted(set(panels) - set(ids)):
        raise ValueError(f"skill panels for unknown specs: {unknown}")
    for s in specs:
        if s.spec_id in missing and (
                s.spec_id not in panels or unlisted_instruments(s, panels[s.spec_id])):
            raise ValueError(f"no baseline for {s.spec_id}, and a stand-in needs its skill "
                             "panel with every instrument of its universe")
    made_up_book = {p.synthetic for p in production}
    if len(made_up_book) > 1:
        raise ValueError("a production book is either real or synthetic, not a mix")

    work = [_prepare(s, digests, paper_texts) for s in specs]
    for w in work:
        if w.early:
            continue
        try:
            w.returns = run_backtest(w.spec)
        except EvaluationRejected as exc:
            w.early += list(exc.reason_codes) or ["EVALUATION_REJECTED"]
            continue
        sid, book, panel = w.spec.spec_id, production, panels.get(w.spec.spec_id)
        if sid not in baselines:
            baselines[sid] = baseline_from_positions(w.returns, panel, stand_ins)
            w.stand_ins += (baseline_note(baselines[sid]),)
        if (not book and stand_ins is not None and panel is not None
                and adds_up(w.returns, panel)):
            book = (synthetic_book(w.returns, panel, stand_ins, now=now),)
        if any(p.synthetic for p in book):
            w.stand_ins += (book_note(book),)
        # Earlier rules don't read the mark; without it their digests stay as they were.
        _evidence(w, baselines[sid], book, comparators.get(sid),
                  mark_absent_book=policy.fate.absent_book_decides_nothing)

    n_trials = max(prior_trial_count + len(specs), 1)
    evaluated = [w for w in work if not w.early and w.evidence is not None]
    variances = {
        w.spec.spec_id: trial_sharpe_variance(prior_trial_sharpes, max(len(w.evidence.dates), 2))
        for w in evaluated
    }
    assessments = [
        assess(w.evidence, n_trials=n_trials,
               trial_sharpe_variance=variances[w.spec.spec_id], policy=policy.fate)
        for w in evaluated
    ]
    family = sum(1 for a in assessments if a.p_overlay is None)
    fates = dict(zip(
        (w.spec.spec_id for w in evaluated),
        decide_family(assessments, policy=policy.fate, now=now),
        strict=True,
    ))

    verdicts: list[ExplorationVerdict] = []
    proposals: list[EvolutionProposal] = []
    for w in work:
        fate = fates.get(w.spec.spec_id) or _early_fate(w.spec, w.early, now)
        al = w.aligned if not w.early else None
        buckets = analyse_conditions(al, conditions, policy) if al else []
        # Nothing follows from how it compares with a made-up strategy.
        comps = (compare_with_production(al, policy)
                 if al and not w.evidence.main_is_synthetic else [])
        exposure = model_exposure(
            w.spec.models, al.dates, needs_model=w.spec.method_kind == "llm",
            readers=[d.extractor_model for d in w.digests if d.extractor_model],
        ) if al else None
        v = build_verdict(
            spec=w.spec, digests=w.digests, fate=fate,
            candidate_returns_sha256=w.returns.sha256() if w.returns else "",
            grade=w.returns.evidence_kind if w.returns else "synthetic",
            dates=al.dates if al else (), buckets=buckets, production=comps,
            policy=policy, decided_at=now, early_reasons=w.early, exposure=exposure,
            stand_ins=w.stand_ins, news_scoring=w.returns.news_scoring if al else None,
        )
        if al and policy.version != "exploration/1":
            v = with_skill_checks(v, run_skill_checks(
                decision=v.decision, approving=v.decision == "candidate_for_approval",
                otherwise="keep_watching", dates=al.dates, gross=al.gross,
                turnover=al.turnover, baseline=al.baseline, cost_bps=w.returns.cost_bps,
                n_trials=n_trials, trial_sharpe_variance=variances[w.spec.spec_id],
                family_size=family, fate_policy=policy.fate,
                panel=panels.get(w.spec.spec_id),
                overlay=policy.fate.judges_overlays
                and w.evidence.overlay_comparator is not None,
                policy=skill_policy,
            ))
        verdicts.append(v)
        proposals += propose(
            w.spec, v,
            digests={d.paper.key: d for d in w.digests},
            library=library, policy=evolution_policy,
        )

    manifest = {
        "schema": "rfa/exploration-run/1",
        "asof": asof.isoformat(),
        "run_at": now,
        "policy": policy.model_dump(mode="json"),
        "evolution_policy": evolution_policy.model_dump(mode="json"),
        "trial_count_before": prior_trial_count,
        "trial_count_after": prior_trial_count + len(specs),
        "verdicts": [{"spec_id": v.spec_id, "decision": v.decision, "sha256": v.sha256()}
                     for v in verdicts],
        "proposals": [p.proposal_id for p in proposals],
        "live_effect": False,
    }
    if comparators:  # absent otherwise, so earlier runs keep their digest
        manifest["overlay_specs"] = sorted(comparators)
    if stand_ins is not None:
        manifest["stand_ins"] = stand_ins.model_dump(mode="json")
    digest = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return ExplorationReport(
        run_id=f"EXP-{asof.strftime('%Y%m%d')}-{digest[:12]}",
        asof=asof.isoformat(), run_at=now,
        policy=manifest["policy"], evolution_policy=manifest["evolution_policy"],
        trial_count_before=prior_trial_count,
        trial_count_after=manifest["trial_count_after"],
        verdicts=tuple(verdicts), proposals=tuple(proposals), manifest_sha256=digest,
    )


def write_report(report: ExplorationReport, directory: str | Path) -> Path:
    """Write the run as one JSON file and append it to the run ledger.

    The directory is the caller's research directory; nothing is written
    into the repository by default.
    """
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    body = report.model_dump(mode="json")
    path = root / f"{report.run_id}.json"
    with path.open("x", encoding="utf-8") as fh:
        json.dump(body, fh, indent=2, sort_keys=True)
    with (root / "exploration_runs.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"run_id": report.run_id, "asof": report.asof,
                             "sha256": report.manifest_sha256,
                             "decisions": {v.spec_id: v.decision for v in report.verdicts}},
                            sort_keys=True) + "\n")
    return path
