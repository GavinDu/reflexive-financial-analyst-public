"""Research and strategy exploration module (reflexive.exploration).

All series here are synthetic and generated from a seed; no market data.
"""

from __future__ import annotations

import ast
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from reflexive.exploration.contracts import (
    Concept,
    ConditionClaim,
    ConditionGate,
    ConditionSeries,
    DataRequirement,
    Lineage,
    PaperDigest,
    ParamRange,
    ProductionStrategy,
    SourceSpan,
    StrategyReturns,
    StrategySpec,
)
from reflexive.exploration.evolution import propose
from reflexive.exploration.explore import explore, write_report
from reflexive.exploration.grounding import check_grounding, normalize
from reflexive.exploration.policy import EvolutionPolicy, ExplorationPolicy
from reflexive.exploration.schemas import export_json_schemas
from reflexive.research.papers.fates import FatePolicy
from reflexive.research.papers.intake import PaperRef, screen_ideas

REPO = Path(__file__).resolve().parents[1]
H = "a" * 64
TARGET = "reflexive.research.sandbox_candidates.news_sentiment.weights"
NOW = "2026-12-19T12:00:00+00:00"

PAPER_TEXT = """Abstract. We show that the tone of firm-specific news predicts
next-day returns: stocks with positive news tone outperform stocks with
negative news tone. The effect is concentrated in calm markets and reverses
when volatility is high, consistent with limits to arbitrage.
Section 5. Robustness. The predictability disappears in high-volatility
regimes, where negative tone is already priced."""

OTHER_TEXT = """We document that analyst revisions forecast returns because
investors under-react to revisions published in daily news."""


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _paper(text=PAPER_TEXT, pid="2001.00001"):
    return PaperRef(
        source="arxiv", paper_id=pid, version="v1", title="News tone and returns",
        published_at="2020-01-15T00:00:00+00:00",
        retrieved_at="2026-12-01T00:00:00+00:00",
        sample_end="2019-12-31", content_sha256=_sha(text),
    )


NEWS = DataRequirement(record_kind="news_event", frequency="daily", min_history_sessions=5)
PRICE = DataRequirement(record_kind="observation", frequency="daily", min_history_sessions=20)


def _digest(text=PAPER_TEXT, quote="tone of firm-specific news predicts next-day returns"):
    cond = ConditionClaim(
        variable="vol_regime", relation="in", values=("calm",),
        text="Effect concentrated in calm markets.",
        span=SourceSpan(locator="Abstract", quote="concentrated in calm markets"),
    )
    fail = ConditionClaim(
        variable="vol_regime", relation="in", values=("stress",),
        text="Disappears when volatility is high.",
        span=SourceSpan(locator="Section 5",
                        quote="predictability disappears in high-volatility regimes"),
    )
    concept = Concept(
        concept_id="news-tone", name="News tone", kind="signal",
        definition="Long positive-tone names, short negative-tone names.",
        mechanism="Slow diffusion of firm news under limits to arbitrage.",
        claimed_direction=1, claimed_effect="Positive next-day spread.",
        stated_conditions=(cond,), stated_failure_modes=(fail,),
        required_data=(NEWS, PRICE),
        spans=(SourceSpan(locator="Abstract", quote=quote),),
    )
    return PaperDigest(
        paper=_paper(text), rationale_tier="B", rationale="Under-reaction to news.",
        concepts=(concept,), extracted_by="llm", extractor_id="test-extractor",
        extracted_at="2026-12-02T00:00:00+00:00",
    )


def _other_digest():
    c = Concept(
        concept_id="analyst-revisions", name="Analyst revisions", kind="behavioral_bias",
        definition="Lean toward names with upward revisions.",
        mechanism="Investors under-react to revisions.",
        claimed_direction=1, claimed_effect="Positive drift after revisions.",
        required_data=(NEWS,),
        spans=(SourceSpan(locator="Abstract", quote="investors under-react to revisions"),),
    )
    return PaperDigest(
        paper=_paper(OTHER_TEXT, pid="2002.00002"), rationale_tier="A",
        rationale="Documented under-reaction.", concepts=(c,), extracted_by="human",
        extractor_id="gavin", extracted_at="2026-12-02T00:00:00+00:00",
    )


def _spec(spec_id="news-tone-ls", **kw):
    base = {
        "spec_id": spec_id, "name": "News tone long-short",
        "paper_keys": ("arxiv:2001.00001v1",), "concept_ids": ("news-tone",),
        "signal_target": TARGET, "params": {"threshold": 0.02, "gross": 1.0},
        "param_ranges": {"threshold": ParamRange(low=0.01, high=0.05, kind="float")},
        "universe": ("AAA", "BBB", "CCC"), "rebalance_days": 1,
        "required_data": (NEWS, PRICE), "lineage": Lineage(generation=0, mutation="paper"),
    }
    base.update(kw)
    return StrategySpec(**base)


def _dates(start: date, n: int) -> tuple[str, ...]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return tuple(out)


DATES = _dates(date(2021, 1, 4), 504)
REGIME = tuple("calm" if (i // 42) % 2 == 0 else "stress" for i in range(len(DATES)))


def _conditions(dates=DATES, regime=REGIME):
    kts = tuple(f"{(date.fromisoformat(d) - timedelta(days=1)).isoformat()}T22:00:00+00:00"
                for d in dates)
    return ConditionSeries(variable="vol_regime", source="test", version="1",
                           dates=dates, values=regime[:len(dates)], knowledge_times=kts)


def _returns(sid, role, gross, *, dates=DATES, kind="post_publication_oos", spec=None,
             turnover=0.1):
    return StrategyReturns(
        strategy_id=sid, role=role, dates=dates, gross=tuple(float(x) for x in gross),
        turnover=tuple([turnover] * len(dates)), cost_bps=1.0, evidence_kind=kind,
        engine="test-engine", engine_config_sha256=H,
        spec_sha256=spec.sha256() if spec else "",
        data_panel_sha256=H if kind == "post_publication_oos" else "",
        lineage_sha256=H if kind == "post_publication_oos" else "",
    )


def _prod(sid, gross, weight=0.5, dates=DATES):
    return ProductionStrategy(
        strategy_id=sid, version="1", description="test", code_sha256=H, config_sha256=H,
        book_weight=weight, approved_at="2020-06-01T00:00:00+00:00",
        returns=_returns(sid, "production", gross, dates=dates, turnover=0.0),
    )


POLICY = ExplorationPolicy(n_boot=499, fate=FatePolicy(n_boot=499))


N_DAYS = len(DATES)


def _world(seed=0, calm=0.0, stress=0.0, edge=0.0, n=N_DAYS):
    rng = np.random.default_rng(seed)
    regime = np.array([r == "calm" for r in REGIME[:n]])
    noise = rng.normal(0, 0.005, n)
    cand = noise + edge + np.where(regime, calm, stress)
    base = rng.normal(0, 0.003, n)
    p1 = rng.normal(0.0003, 0.006, n)
    p2 = 0.9 * noise + rng.normal(0, 0.002, n)  # shares the candidate's noise
    return cand, base, p1, p2


def _run(cand, base, p1, p2, *, spec=None, kind="post_publication_oos", dates=DATES,
         texts=None, digests=None, runner=None, conditions=None, library=()):
    spec = spec or _spec()
    digest = _digest()
    digests = digests if digests is not None else {digest.paper.key: digest}
    texts = texts if texts is not None else {digest.paper.key: PAPER_TEXT}
    calls = []

    def default_runner(s):
        calls.append(s.spec_id)
        return _returns(s.spec_id, "candidate", cand, dates=dates, kind=kind, spec=s)

    report = explore(
        asof=date(2026, 12, 19), specs=[spec], digests=digests, paper_texts=texts,
        run_backtest=runner or default_runner,
        baseline=_returns("b1", "baseline", base, dates=dates, kind=kind, turnover=0.0),
        production=[_prod("prod-macro", p1, dates=dates), _prod("prod-news", p2, dates=dates)],
        conditions=conditions if conditions is not None else [_conditions(dates)],
        library=library, policy=POLICY, now=NOW,
    )
    return report, calls


# -- grounding -------------------------------------------------------------------

def test_grounded_digest_passes_and_folds_pdf_noise():
    assert check_grounding(_digest(), PAPER_TEXT) == []
    assert normalize("Tone\u2019s ef-\nfect") == "tone's effect"


def test_invented_quote_and_wrong_text_are_caught():
    bad = _digest(quote="news tone triples returns in every market")
    assert any(p.startswith("QUOTE_NOT_IN_PAPER") for p in check_grounding(bad, PAPER_TEXT))
    assert check_grounding(_digest(), PAPER_TEXT + " extra")[0].startswith("TEXT_HASH_MISMATCH")


def test_ungrounded_digest_is_rejected_before_any_backtest():
    cand, base, p1, p2 = _world()
    bad = _digest(quote="news tone triples returns in every market")
    report, calls = _run(cand, base, p1, p2, digests={bad.paper.key: bad})
    v = report.verdicts[0]
    assert calls == []
    assert v.decision == "reject" and "UNGROUNDED_DIGEST" in v.reason_codes


# -- contracts -------------------------------------------------------------------

def test_condition_label_must_be_known_before_the_session():
    with pytest.raises(ValueError, match="not known before"):
        ConditionSeries(variable="vol_regime", source="t", version="1",
                        dates=("2021-01-04",), values=("calm",),
                        knowledge_times=("2021-01-04T13:00:00+00:00",))


def test_contract_rules():
    with pytest.raises(ValueError, match="sandbox_candidates"):
        _spec(signal_target="os.system")
    with pytest.raises(ValueError, match="outside its stated range"):
        _spec(params={"threshold": 0.5, "gross": 1.0})
    with pytest.raises(ValueError, match="generation 0"):
        Lineage(generation=0, mutation="paper", parents=("x",))
    with pytest.raises(ValueError, match="evolved spec"):
        Lineage(generation=1, mutation="gate", parents=("x",))
    with pytest.raises(ValueError, match="name the spec"):
        _returns("c", "candidate", [0.0] * 3, dates=DATES[:3])
    with pytest.raises(ValueError, match="lineage digest"):
        StrategyReturns(strategy_id="c", role="baseline", dates=DATES[:2], gross=(0.0, 0.0),
                        turnover=(0.0, 0.0), cost_bps=1.0, evidence_kind="post_publication_oos",
                        engine="e", engine_config_sha256=H)
    with pytest.raises(ValueError, match="unknown"):
        ConditionGate(variable="vol_regime", values=("unknown",))


def test_spec_maps_onto_the_daily_paper_screen():
    idea = _spec().to_idea_spec(_digest())
    assert idea.required_datasets == ("news_event", "observation")
    assert idea.free_parameters == 2
    res = screen_ideas([idea], asof=date(2026, 12, 19),
                       available_datasets=["news_event", "observation"])
    assert res[0].passed and res[0].selected


# -- verdicts --------------------------------------------------------------------

def test_synthetic_evidence_never_gives_a_usable_verdict():
    cand, base, p1, p2 = _world(edge=0.003)
    report, _ = _run(cand, base, p1, p2, kind="synthetic")
    v = report.verdicts[0]
    assert v.decision == "insufficient_evidence"
    assert v.reason_codes[0] == "SYNTHETIC_EVIDENCE"
    assert v.conditions  # mechanics still run and are visible
    assert not any(c.confirmed_by_test for c in (*v.preconditions, *v.never_use))
    assert v.live_effect is False and v.broker_execution_allowed is False
    assert report.proposals == ()


def test_strong_independent_edge_is_a_candidate_for_approval():
    cand, base, p1, _ = _world(edge=0.0015)
    rng = np.random.default_rng(9)
    p2 = rng.normal(0.0002, 0.006, len(cand))
    report, _ = _run(cand, base, p1, p2)
    v = report.verdicts[0]
    assert v.decision == "candidate_for_approval", v.reason_codes
    assert v.requires_human_approval
    kinds = {p.mutation for p in report.proposals}
    assert "robustness" in kinds
    for p in report.proposals:
        assert p.child.lineage.discovered_through == v.evidence_last_date
        assert p.child.lineage.generation == 1
        if p.mutation == "robustness":
            assert 0.01 <= p.child.params["threshold"] <= 0.05


def test_conditional_edge_gives_preconditions_never_use_and_a_gated_child():
    cand, base, p1, p2 = _world(calm=0.002, stress=-0.0025)
    report, _ = _run(cand, base, p1, p2)
    v = report.verdicts[0]
    status = {(b.variable, b.value): b.status for b in v.conditions}
    assert status[("vol_regime", "calm")] == "supports"
    assert status[("vol_regime", "stress")] == "harms"
    assert v.decision in ("evolve_and_retest", "candidate_for_approval"), v.reason_codes
    tested_pre = [c for c in v.preconditions if c.basis == "tested"]
    assert tested_pre[0].values == ("calm",)
    tested_never = [c for c in v.never_use if c.basis == "tested" and c.variable == "vol_regime"]
    assert tested_never[0].values == ("stress",)
    declared = [c for c in v.never_use if c.basis == "paper_declared"]
    assert declared and declared[0].confirmed_by_test
    gate = [p for p in report.proposals if p.mutation == "gate"]
    assert gate and gate[0].child.gates[0].values == ("calm",)


def test_null_world_is_not_a_candidate():
    cand, base, p1, p2 = _world(seed=3)
    v = _run(cand, base, p1, p2)[0].verdicts[0]
    assert v.decision in ("keep_watching", "reject")
    assert not v.requires_human_approval


def test_short_holdout_is_insufficient_evidence():
    dates = DATES[:60]
    cand, base, p1, p2 = _world(edge=0.003, n=60)
    v = _run(cand, base, p1, p2, dates=dates)[0].verdicts[0]
    assert v.decision == "insufficient_evidence"
    assert "INSUFFICIENT_HOLDOUT" in v.reason_codes
    assert all(b.status == "untested" for b in v.conditions)
    assert v.untested


def test_in_sample_and_mismatched_returns_are_rejected():
    early = _dates(date(2019, 6, 3), 504)
    cand, base, p1, p2 = _world(edge=0.003)
    v = _run(cand, base, p1, p2, dates=early,
             conditions=[_conditions(early)])[0].verdicts[0]
    assert v.decision == "reject" and "IN_SAMPLE_EVIDENCE" in v.reason_codes

    def wrong(s):
        return _returns(s.spec_id, "candidate", cand, spec=_spec("other-spec"))
    v = _run(cand, base, p1, p2, runner=wrong)[0].verdicts[0]
    assert v.decision == "reject" and "RETURNS_DO_NOT_MATCH_SPEC" in v.reason_codes


def test_production_comparison_flags_redundant_and_independent():
    cand, base, p1, p2 = _world(edge=0.0005)
    v = _run(cand, base, p1, p2)[0].verdicts[0]
    rel = {c.strategy_id: c for c in v.production}
    assert rel["prod-news"].relation in ("redundant", "better_substitute", "worse")
    assert rel["prod-news"].corr > 0.8
    assert abs(rel["prod-macro"].corr) < 0.3
    if rel["prod-news"].relation == "redundant":
        assert any(c.variable == "alongside" for c in v.never_use)


# -- evolution -------------------------------------------------------------------

def test_child_evaluated_on_its_discovery_window_is_rejected():
    cand, base, p1, p2 = _world(calm=0.002, stress=-0.0025)
    report, _ = _run(cand, base, p1, p2)
    child = next(p.child for p in report.proposals if p.mutation == "gate")
    v = _run(cand, base, p1, p2, spec=child)[0].verdicts[0]
    assert v.decision == "reject" and "EVALUATED_ON_DISCOVERY_DATA" in v.reason_codes

    later = _dates(date.fromisoformat(DATES[-1]) + timedelta(days=1), 300)
    c2, b2, q1, q2 = _world(seed=5, calm=0.002, stress=-0.0025, n=300)
    regime = REGIME[:300]
    v2 = _run(c2, b2, q1, q2, spec=child, dates=later,
              conditions=[_conditions(later, regime)])[0].verdicts[0]
    assert "EVALUATED_ON_DISCOVERY_DATA" not in v2.reason_codes
    assert v2.n_days == 300
    digests = {_digest().paper.key: _digest()}
    assert propose(child, v2, digests=digests, policy=EvolutionPolicy(max_generation=1)) == []


def test_evolution_budget_and_depth_are_capped():
    cand, base, p1, p2 = _world(calm=0.002, stress=-0.0025)
    report, _ = _run(cand, base, p1, p2, library=[_other_digest()])
    v = report.verdicts[0]
    spec = _spec()
    digests = {_digest().paper.key: _digest()}
    assert len(propose(spec, v, digests=digests, library=[_other_digest()],
                       policy=EvolutionPolicy(max_children_per_parent=1))) == 1
    with pytest.raises(ValueError, match="does not belong"):
        propose(_spec("someone-else"), v, digests=digests)
    assert any(p.mutation == "recombine" and p.requires_new_code for p in report.proposals)


# -- reports, schemas, boundaries -----------------------------------------------

def test_report_is_written_once_and_never_live(tmp_path):
    cand, base, p1, p2 = _world(edge=0.001)
    report, _ = _run(cand, base, p1, p2)
    path = write_report(report, tmp_path)
    body = json.loads(path.read_text())
    assert body["live_effect"] is False
    assert all(v["broker_execution_allowed"] is False for v in body["verdicts"])
    with pytest.raises(FileExistsError):
        write_report(report, tmp_path)
    again, _ = _run(cand, base, p1, p2)
    assert again.manifest_sha256 == report.manifest_sha256


def test_published_json_schemas_match_models():
    published = REPO / "schemas" / "research-exploration"
    expected = export_json_schemas()
    assert sorted(p.name for p in published.glob("*.json")) == sorted(expected)
    for name, schema in expected.items():
        on_disk = json.loads((published / name).read_text(encoding="utf-8"))
        assert on_disk == json.loads(json.dumps(schema)), f"{name} is stale"


FORBIDDEN_ROOTS = {"data_loader", "rfa", "requests", "httpx", "urllib", "socket",
                   "subprocess", "yfinance", "fredapi", "openai", "google",
                   "nautilus_trader", "ib_insync", "alpaca", "ccxt"}
FORBIDDEN_MODULES = {"reflexive.research.papers.approval", "reflexive.research.approvals",
                     "reflexive.research.broker_boundary", "reflexive.platform"}


def test_module_imports_no_data_layer_broker_or_approval_writer():
    pkg = REPO / "reflexive" / "exploration"
    for path in sorted(pkg.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = "reflexive.exploration" if node.level == 1 else "reflexive"
                    names = [f"{base}.{node.module}" if node.module else base]
                else:
                    names = [node.module or ""]
            for name in names:
                assert name.split(".")[0] not in FORBIDDEN_ROOTS, (path.name, name)
                assert not any(name == m or name.startswith(m + ".")
                               for m in FORBIDDEN_MODULES), (path.name, name)
            if isinstance(node, ast.Attribute):
                assert node.attr not in {"finalize_promotion", "integrate_into_main"}, path.name


def test_baseline_can_be_given_per_spec():
    """Exposure-matched baselines differ by spec (cash for market-neutral)."""
    cand, _, p1, _ = _world(edge=0.001)
    spec = _spec()
    digest = _digest()
    common = {
        "asof": date(2026, 12, 19), "specs": [spec], "digests": {digest.paper.key: digest},
        "paper_texts": {digest.paper.key: PAPER_TEXT},
        "run_backtest": lambda s: _returns(s.spec_id, "candidate", cand, spec=s),
        "production": [_prod("prod-macro", p1)], "conditions": [_conditions()],
        "policy": POLICY, "now": NOW,
    }
    cash = _returns("cash", "baseline", [0.0] * N_DAYS, turnover=0.0)
    one = explore(baseline=cash, **common)
    per_spec = explore(baseline={spec.spec_id: cash}, **common)
    assert one.verdicts[0].sha256() == per_spec.verdicts[0].sha256()
    with pytest.raises(ValueError, match="no baseline"):
        explore(baseline={"other": cash}, **common)


def test_overlay_comparator_judges_a_spec_as_a_risk_overlay():
    """paper-fate/2: a spec with a comparator is judged as an overlay against it."""
    rng = np.random.default_rng(11)
    book = rng.normal(0.0004, 0.01, N_DAYS)
    _, _, p1, _ = _world()
    spec = _spec()
    digest = _digest()
    common = {
        "asof": date(2026, 12, 19), "specs": [spec], "digests": {digest.paper.key: digest},
        "paper_texts": {digest.paper.key: PAPER_TEXT},
        "run_backtest": lambda s: _returns(s.spec_id, "candidate", 0.7 * book, spec=s,
                                           turnover=0.0),
        "baseline": _returns("cash", "baseline", [0.0] * N_DAYS, turnover=0.0),
        "production": [_prod("prod-macro", p1)], "conditions": [_conditions()],
        "policy": POLICY, "now": NOW,
    }
    comp = _returns("plain-sizing", "baseline", book, turnover=0.0)
    report = explore(overlay_comparators={spec.spec_id: comp}, **common)
    v = report.verdicts[0]
    assert v.unconditional["policy_version"] == "paper-fate/2"
    assert v.unconditional["overlay"]["comparator"] == "plain-sizing"
    assert v.unconditional["overlay"]["vol_match_scale"] == pytest.approx(0.7)
    assert "OVERLAY_DOWNSIDE_NOT_LOWER_AT_MATCHED_VOL" in v.reason_codes
    plain = explore(**common)
    assert "overlay" not in plain.verdicts[0].unconditional
    assert plain.run_id != report.run_id
    with pytest.raises(ValueError, match="unknown specs"):
        explore(overlay_comparators={"other": comp}, **common)
    other_cost = comp.model_copy(update={"cost_bps": 9.0})
    bad = explore(overlay_comparators={spec.spec_id: other_cost}, **common)
    assert bad.verdicts[0].decision == "reject"
    assert "OVERLAY_COMPARATOR_MISMATCH" in bad.verdicts[0].reason_codes
