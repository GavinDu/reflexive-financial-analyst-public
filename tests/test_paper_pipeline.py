"""Paper pipeline: fates, the human approval gate, and registry hardening."""

from __future__ import annotations

import ast
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import rfa_core
from reflexive.bayes.investigate.store import Store
from reflexive.core.state import build_state_from_frames, make_synthetic_bars
from reflexive.research import registry
from reflexive.research.approvals import ApproverPolicy
from reflexive.research.papers import approval as fate_approval
from reflexive.research.papers.fates import EvidenceBundle, Fate, FatePolicy
from reflexive.research.papers.intake import IdeaSpec, PaperRef
from reflexive.research.papers.pipeline import CandidateBuild, run_daily
from reflexive.research.registry import (
    Registry,
    finalize_promotion,
    record_decision,
    request_approval,
    run_promotion_protocol,
)
from reflexive.research.skill_contracts import SimplestInput, SkillPanel

ROOT = Path(__file__).resolve().parents[1]
GOOD_TARGET = "reflexive.research.sandbox_candidates.ts_momentum.weights"
POLICY = ApproverPolicy(approvers=frozenset({"Gavin"}))
ASOF = date(2026, 12, 13)


def _idea(pid: str, summary: str) -> IdeaSpec:
    ref = PaperRef(
        source="arxiv", paper_id=pid, version="v1", title=summary,
        published_at="2023-06-01T00:00:00+00:00",
        retrieved_at="2026-12-01T00:00:00+00:00", sample_end="2022-12-31",
        content_sha256=hashlib.sha256(pid.encode()).hexdigest(),
    )
    return IdeaSpec(
        paper=ref, idea_summary=summary, method_kind="rule",
        required_datasets=("prices",), asset_universe=("SPY",),
        rebalance_days=21, free_parameters=1,
    )


# (mean gross, main mean, holdout days) per scenario, keyed by paper id
SCENARIOS = {
    "1": (0.002, 0.0, 504),  # strong edge, helps main -> integrate
    "2": (0.002, 0.004, 504),  # edge but main is stronger -> keep independent
    "3": (0.0, 0.0, 504),  # nothing -> discard
}


def _evaluator(seed_base: int = 0, evidence_kind: str = "post_publication_oos", panel=True):
    def evaluate(cand, idea):
        mean, main_mean, n = SCENARIOS[idea.paper.paper_id]
        rng = np.random.default_rng(seed_base + int(idea.paper.paper_id))
        dates = pd.bdate_range("2023-06-02", periods=n).strftime("%Y-%m-%d")
        gross = rng.normal(mean, 0.008, n)
        main = rng.normal(main_mean, 0.008, n)
        base = rng.normal(0.0, 0.008, n)
        return EvidenceBundle(
            candidate_id=cand.id, paper_key=idea.paper.key,
            holdout_start=idea.paper.holdout_start().isoformat(),
            dates=tuple(dates), gross=tuple(map(float, gross)),
            turnover=tuple(map(float, np.abs(np.diff(_side(n), prepend=0.0)))),
            cost_bps=0.0, baseline=tuple(map(float, base)),
            main=tuple(map(float, main)), replication=(0.001, 0.002, 0.0),
            data_panel_sha256="0" * 64, data_vintage_asof="2026-12-12",
            evidence_kind=evidence_kind, lineage_sha256="1" * 64,
            skill_panel=_panel(cand.id, tuple(dates), gross) if panel else None,
        )
    return evaluate


def _side(n):
    return np.random.default_rng(77).choice([-1.0, 1.0], n)


def _panel(sid, dates, gross):
    """Positions that earn ``gross`` by being on the right side of a coin flip each day."""
    side = _side(len(gross))
    return SkillPanel(
        strategy_id=sid, dates=dates, instruments=("SPY",),
        positions=tuple((float(s),) for s in side),
        asset_returns=tuple((float(x),) for x in gross * side),
        simplest=SimplestInput(description="its own trend", is_whole_signal=True))


def _build(idea):
    return CandidateBuild(name=f"tsmom {idea.paper.paper_id}", target=GOOD_TARGET,
                          params={"lookback": 252})


def _run(tmp_path, ideas=None, build=_build, evidence_kind="post_publication_oos",
         panel=True, policy=None):
    reg = Registry(tmp_path / "research")
    ideas = ideas or [_idea(k, f"idea {k}") for k in SCENARIOS]
    res = run_daily(asof=ASOF, ideas=ideas, available_datasets=["prices"],
                    registry=reg, build_candidate=build,
                    evaluate=_evaluator(evidence_kind=evidence_kind, panel=panel),
                    fate_policy=policy, now="2026-12-23T00:00:00+00:00")
    return reg, res


def test_three_fates_are_assigned_and_nothing_goes_live(tmp_path):
    reg, res = _run(tmp_path)
    fates = {r.paper_key: r.fate for r in res.recommendations}
    assert fates["arxiv:1v1"] == Fate.INTEGRATE
    assert fates["arxiv:2v1"] == Fate.KEEP_INDEPENDENT
    assert fates["arxiv:3v1"] == Fate.DISCARD
    assert all(r.live_effect is False for r in res.recommendations)
    assert reg.promoted_features() == []
    assert reg.trial_count() == 3
    assert (reg.root / "paper_runs.jsonl").exists()


def test_an_approval_without_its_positions_is_stopped_unless_the_setting_allows_it(tmp_path):
    fates = {}
    for name, panel, policy in (
            ("with", True, FatePolicy()), ("before", False, FatePolicy(version="paper-fate/2")),
            ("blocks", False, FatePolicy()),
            ("allowed", False, FatePolicy(check_not_run="allowed"))):
        reg, res = _run(tmp_path / name, panel=panel, policy=policy)
        recs = {r.paper_key: r for r in res.recommendations}
        fates[name] = [recs[f"arxiv:{k}v1"].fate.value for k in SCENARIOS]
        if name == "before":
            assert all("skill_checks" not in r.metrics for r in res.recommendations)
        if name == "blocks":
            rec = recs["arxiv:1v1"]
            assert rec.reason_codes == (
                "SKILL_CHECK_NOT_RUN:no_change", "SKILL_CHECK_NOT_RUN:shuffled",
                "SKILL_CHECK_NOT_RUN:simplest", "IMPROVES_MAIN_FLOW")
            assert not rec.requires_human_approval
            assert rec.metrics["skill_checks"]["fate_before_checks"] == "integrate"
            assert reg.get(rec.candidate_id).status == "rejected"
        if name == "allowed":
            assert recs["arxiv:1v1"].reason_codes[0] == "IMPROVES_MAIN_FLOW"
            assert "SKILL_CHECK_NOT_RUN:simplest" in recs["arxiv:1v1"].reason_codes
            assert not any("SKILL" in c for c in recs["arxiv:3v1"].reason_codes)  # a no stays a no
    assert fates["with"] == fates["before"] == fates["allowed"] \
        == ["integrate", "keep_independent", "discard"]
    assert fates["blocks"] == ["discard"] * 3


def test_an_approval_that_skipped_the_checks_cannot_be_authorised(tmp_path):
    _, res = _run(tmp_path)
    good = next(r for r in res.recommendations if r.fate == Fate.INTEGRATE)
    store = Store(":memory:")

    def problems(rec):
        fate_approval.open_fate_review(rec, store)
        fate_approval.record_fate_review(rec, store, "approve", "Gavin", POLICY)
        return fate_approval.approval_problems(rec, store, POLICY)
    try:
        assert problems(good) == []
        bare = {k: v for k, v in good.metrics.items() if k != "skill_checks"}
        assert problems(good.model_copy(update={"metrics": bare})) == ["skill_checks_not_applied"]
        failed = {**good.metrics["skill_checks"], "shuffled": "failed"}
        assert problems(good.model_copy(update={"metrics": {**bare, "skill_checks": failed}})) \
            == ["skill_check_failed"]
        # A recommendation made under an earlier rule is still judged by that rule.
        assert problems(good.model_copy(update={"metrics": bare,
                                                "policy_version": "paper-fate/2"})) == []
    finally:
        store.close()


def test_same_idea_is_not_retested_next_day(tmp_path):
    reg, _ = _run(tmp_path)
    res = run_daily(asof=ASOF, ideas=[_idea("1", "idea 1")], available_datasets=["prices"],
                    registry=reg, build_candidate=_build, evaluate=_evaluator())
    assert res.recommendations == []
    assert "DUPLICATE_IDEA" in res.screened[0].reasons


def test_short_holdout_is_discarded(tmp_path):
    SCENARIOS["9"] = (0.003, 0.0, 100)
    try:
        _, res = _run(tmp_path, ideas=[_idea("9", "idea 9")])
    finally:
        del SCENARIOS["9"]
    rec = res.recommendations[0]
    assert rec.fate == Fate.DISCARD and "INSUFFICIENT_HOLDOUT" in rec.reason_codes


def test_candidate_outside_sandbox_is_never_run(tmp_path):
    def bad_build(idea):
        return CandidateBuild(name="escape", params={},
                              target="reflexive.core.strategies.strategy_weekly_trend")

    def must_not_run(cand, idea):
        raise AssertionError("evaluated a candidate that failed the sandbox check")

    reg = Registry(tmp_path / "research")
    res = run_daily(asof=ASOF, ideas=[_idea("1", "idea 1")], available_datasets=["prices"],
                    registry=reg, build_candidate=bad_build, evaluate=must_not_run)
    rec = res.recommendations[0]
    assert rec.fate == Fate.DISCARD and "SANDBOX_VIOLATION" in rec.reason_codes


def test_integrate_requires_human_approval(tmp_path, monkeypatch):
    reg, res = _run(tmp_path)
    rec = next(r for r in res.recommendations if r.fate == Fate.INTEGRATE)
    store = Store(":memory:")
    try:
        with pytest.raises(PermissionError):
            fate_approval.integrate_into_main(rec, reg, store, POLICY)
        fate_approval.open_fate_review(rec, store)
        with pytest.raises(PermissionError):
            fate_approval.record_fate_review(rec, store, "approve", "paper-pipeline", POLICY)
        with pytest.raises(PermissionError):
            fate_approval.record_fate_review(rec, store, "approve", "Someone Else", POLICY)
        fate_approval.record_fate_review(rec, store, "approve", "Gavin", POLICY)
        cand = fate_approval.integrate_into_main(rec, reg, store, POLICY)
        assert cand.status == "promoted"
        assert [c.id for c in reg.promoted_features(store)] == [cand.id]
        # The approval holds for the core it was judged with, and no other.
        assert cand.approval["core_version"] == rfa_core.CORE_VERSION
        with monkeypatch.context() as other:
            other.setattr(registry, "CORE_VERSION", "0.0.1")
            assert registry.live_binding_problems(cand, store) == ["core_changed_since_approval"]
        # A later rejection revokes the live status.
        fate_approval.record_fate_review(rec, store, "reject", "Gavin", POLICY)
        assert reg.promoted_features(store) == []
    finally:
        store.close()


@pytest.mark.parametrize("kind", ["synthetic", "replication"])
def test_approved_synthetic_or_replication_evidence_cannot_enter_main(tmp_path, kind):
    reg, res = _run(tmp_path, evidence_kind=kind)
    rec = next(r for r in res.recommendations if r.fate == Fate.INTEGRATE)
    store = Store(":memory:")
    try:
        fate_approval.open_fate_review(rec, store)
        fate_approval.record_fate_review(rec, store, "approve", "Gavin", POLICY)
        with pytest.raises(PermissionError, match="post-publication"):
            fate_approval.integrate_into_main(rec, reg, store, POLICY)
        assert reg.promoted_features(store) == []
    finally:
        store.close()


def test_keep_independent_cannot_enter_main_and_token_cannot_be_forged(tmp_path):
    reg, res = _run(tmp_path)
    rec = next(r for r in res.recommendations if r.fate == Fate.KEEP_INDEPENDENT)
    store = Store(":memory:")
    try:
        fate_approval.open_fate_review(rec, store)
        fate_approval.record_fate_review(rec, store, "approve", "Gavin", POLICY)
        assert fate_approval.authorize_fate(rec, store, POLICY).fate == Fate.KEEP_INDEPENDENT
        with pytest.raises(PermissionError):
            fate_approval.integrate_into_main(rec, reg, store, POLICY)
    finally:
        store.close()
    with pytest.raises(PermissionError):
        fate_approval.AuthorizedFate("x", Fate.INTEGRATE, "s", "Gavin", "r", "c", "t")


def test_tampered_report_drops_out_of_live_set(tmp_path):
    reg, res = _run(tmp_path)
    rec = next(r for r in res.recommendations if r.fate == Fate.INTEGRATE)
    store = Store(":memory:")
    try:
        fate_approval.open_fate_review(rec, store)
        fate_approval.record_fate_review(rec, store, "approve", "Gavin", POLICY)
        cand = fate_approval.integrate_into_main(rec, reg, store, POLICY)
        path = Path(cand.report_path)
        path.write_text(path.read_text().replace('"integrate"', '"keep_independent"'))
        assert reg.promoted_features() == []
    finally:
        store.close()


def test_pipeline_module_has_no_path_to_live():
    src = (ROOT / "reflexive/research/papers/pipeline.py").read_text()
    tree = ast.parse(src)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
            imported.update(a.name for a in node.names)
        if isinstance(node, ast.Constant) and node.value == "promoted":
            pytest.fail("pipeline must never set status 'promoted'")
    assert "approval" not in imported
    assert "finalize_promotion" not in imported
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"integrate_into_main", "finalize_promotion", "authorize_fate"}


# ---- registry hardening -------------------------------------------------


def test_reregistration_never_overwrites(tmp_path):
    reg = Registry(tmp_path / "research")
    a = reg.register("x", "strategy", "reflexive.core.strategies.strategy_weekly_trend")
    b = reg.register("x", "strategy", "reflexive.core.strategies.strategy_weekly_trend")
    assert a.id != b.id and reg.trial_count() == 2
    Path(reg._path(b.id)).unlink()
    assert reg.trial_count() == 2  # ledger keeps the budget


def test_hand_edited_promoted_status_is_not_live(tmp_path):
    reg = Registry(tmp_path / "research")
    c = reg.register("x", "strategy", "reflexive.core.strategies.strategy_weekly_trend")
    data = json.loads(reg._path(c.id).read_text())
    data["status"] = "promoted"
    reg._path(c.id).write_text(json.dumps(data))
    assert reg.promoted_features() == []
    c.status = "promoted"
    with pytest.raises(PermissionError):
        reg.save(c)


@pytest.fixture(scope="module")
def close():
    return make_synthetic_bars(years=4, seed=11)["close"]


def test_latest_review_wins_and_bots_cannot_approve(close, tmp_path):
    reg = Registry(tmp_path / "research")
    c = reg.register("wt", "strategy", "reflexive.core.strategies.strategy_weekly_trend",
                     params={"ticker": "SPY"})
    run_promotion_protocol(c.id, close, build_state_from_frames, reg,
                           train_days=504, test_days=63)
    store = Store(":memory:")
    try:
        request_approval(c.id, reg, store, actor="test")
        with pytest.raises(PermissionError):
            record_decision(c.id, reg, store, "approve", reviewer="research")
        record_decision(c.id, reg, store, "approve", reviewer="Gavin", policy=POLICY)
        record_decision(c.id, reg, store, "more-evidence", reviewer="Gavin", policy=POLICY)
        with pytest.raises(PermissionError):
            finalize_promotion(c.id, reg, store, policy=POLICY)
    finally:
        store.close()
