"""Without a main book a strategy can't be a copy of it, nor an improvement to it.

Every series is made up from a seed; no market data.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from reflexive.exploration.policy import ExplorationPolicy
from reflexive.research.papers import approval
from reflexive.research.papers.fates import (
    Fate,
    FatePolicy,
    OverlayComparator,
    assess,
    decide_family,
)
from reflexive.research.papers.skill import run_skill_checks
from reflexive.research.selection_bias import max_drawdown
from tests import test_exploration_module as em
from tests.test_stand_ins import ON, POLICY, N, _bundle, _run, _supplied, _world

BEFORE = ExplorationPolicy(version="exploration/3", n_boot=499,
                           fate=FatePolicy(version="paper-fate/3", n_boot=499))
CASH = em._returns("b1", "baseline", np.zeros(N), turnover=0.0)


def _rec(ev, version="paper-fate/6"):
    policy = FatePolicy(version=version, n_boot=499)
    a = assess(ev, n_trials=1, trial_sharpe_variance=1 / N, policy=policy)
    return decide_family([a], policy=policy, now=em.NOW)[0]


def _alone(w, r, **kw):
    kw = {"baseline": CASH, "stand_ins": None} | kw
    return _run(w, r, **kw).verdicts[0]


@pytest.mark.parametrize("size", [1.0, 24.0])
def test_how_deep_a_strategy_once_fell_does_not_make_it_a_copy(size):
    w, r = _world(edge=0.013)
    w = w * size
    deep = max_drawdown((w * r).sum(axis=1)) < -0.2
    assert deep == (size > 1)
    was, v = _alone(w, r, policy=BEFORE), _alone(w, r)
    # Before, the same strategy was a copy or an improvement depending on its size alone.
    assert was.reason_codes == (("REDUNDANT_WITH_MAIN",) if deep else ("IMPROVES_MAIN_FLOW",))
    assert was.decision == ("reject" if deep else "candidate_for_approval")
    assert v.decision == "candidate_for_approval" and v.requires_human_approval
    assert v.reason_codes == ("STANDALONE_EDGE", "NO_MAIN_BOOK")
    assert v.unconditional["fate"] == "keep_independent" and v.unconditional["main_is_absent"]
    assert "no main book" in v.headline and v.stand_ins == () and v.production == ()
    assert v.policy_version == "exploration/6"
    # A made-up book in its place gives the same answer.
    filled = _alone(w, r, stand_ins=ON)
    assert (filled.decision, filled.unconditional["fate"]) == (v.decision, "keep_independent")
    assert filled.reason_codes == ("STANDALONE_EDGE", "SYNTHETIC_MAIN_BOOK")


def test_no_edge_is_still_no_edge_and_a_check_not_run_still_blocks():
    w, r = _world(edge=0.0)
    was, v = _alone(w, r, policy=BEFORE), _alone(w, r)
    assert (v.decision, v.reason_codes) == (was.decision, was.reason_codes)
    assert "NO_MAIN_BOOK" not in v.reason_codes and v.decision != "candidate_for_approval"
    w, r = _world(edge=0.013)
    for kw, missing in (({"simplest": None}, ("simplest",)),
                        ({"panel": False}, ("no_change", "shuffled", "simplest"))):
        v = _alone(w * 24, r, **kw)
        assert v.skill_checks.missing == missing and v.decision == "keep_watching"
        assert not v.requires_human_approval and "main book" not in v.headline


def test_a_book_that_was_supplied_is_judged_as_before():
    x = np.random.default_rng(5).normal(0.0015, 0.006, N)
    deep = np.random.default_rng(6).normal(0.006, 0.045, N)
    assert max_drawdown(deep) < -0.2
    cases = {
        "adds": (_bundle(x), ("IMPROVES_MAIN_FLOW",)),
        "copy": (_bundle(x, main=x * 1.0001), ("REDUNDANT_WITH_MAIN",)),
        "flat": (_bundle(x, main=np.zeros(N)), ("IMPROVES_MAIN_FLOW",)),
        "flat, deep": (_bundle(deep, main=np.zeros(N)), ("REDUNDANT_WITH_MAIN",)),
        "made up": (_bundle(x, main_is_synthetic=True), ("STANDALONE_EDGE", "SYNTHETIC_MAIN_BOOK")),
    }
    for name, (ev, codes) in cases.items():
        old, new = _rec(ev, "paper-fate/3"), _rec(ev)
        assert new.reason_codes == codes, name
        assert old.model_copy(update={"policy_version": "paper-fate/6"}) == new
    w, r = _world()
    was, v = (_run(w, r, stand_ins=None, policy=p, **_supplied(w)).verdicts[0]
              for p in (BEFORE, POLICY))
    assert v.unconditional | {"policy_version": ""} == was.unconditional | {"policy_version": ""}
    assert v.model_copy(update={"policy_version": "", "unconditional": {}}) \
        == was.model_copy(update={"policy_version": "", "unconditional": {}})


@pytest.mark.parametrize("version", ["paper-fate/1", "paper-fate/2", "paper-fate/3"])
def test_earlier_rules_do_not_read_the_mark(version):
    x = np.random.default_rng(6).normal(0.006, 0.045, N)
    flat = _bundle(x, main=np.zeros(N))
    absent = _bundle(x, main=np.zeros(N), main_is_absent=True)
    old = _rec(absent, version)
    assert old.reason_codes == ("REDUNDANT_WITH_MAIN",) and "main_is_absent" not in old.metrics
    assert absent.sha256() != flat.sha256()
    assert "main_is_absent" not in _alone(*_world(), policy=BEFORE).unconditional


def test_absent_means_absent():
    x = np.full(N, 0.001)
    with pytest.raises(ValueError, match="absent main book"):
        _bundle(x, main=x, main_is_absent=True)
    with pytest.raises(ValueError, match="absent main book"):
        _bundle(x, main=np.zeros(N), main_is_absent=True, main_is_synthetic=True)


def test_a_risk_overlay_is_judged_by_its_own_test_with_or_without_a_book():
    rng = np.random.default_rng(3)
    calm = np.repeat(rng.random(N // 21 + 1) < 0.8, 21)[:N]
    book = np.where(calm, rng.normal(0.001, 0.006, N), rng.normal(-0.006, 0.03, N))
    ev = {"overlay_comparator": OverlayComparator(
        name="book", gross=tuple(map(float, book)), turnover=(0.0,) * N)}
    with_book = _rec(_bundle(np.where(calm, book, 0.1 * book), **ev))
    alone = _rec(_bundle(np.where(calm, book, 0.1 * book), main=np.zeros(N),
                         main_is_absent=True, **ev))
    assert with_book.fate == alone.fate == Fate.INTEGRATE
    assert alone.reason_codes == (*with_book.reason_codes, "NO_MAIN_BOOK")
    with pytest.raises(PermissionError, match="without a main book"):
        approval.integrate_into_main(alone, None, None, None)


def test_the_new_version_still_needs_the_checks():
    x = np.random.default_rng(5).normal(0.0015, 0.006, N)
    rec = _rec(_bundle(x, main=np.zeros(N), main_is_absent=True))
    assert rec.fate == Fate.KEEP_INDEPENDENT
    assert approval.approval_problems(rec, None, None) == ["skill_checks_not_applied"]
    checks = run_skill_checks(
        decision="keep_independent", approving=True, otherwise="discard", dates=em.DATES,
        gross=x, turnover=np.zeros(N), baseline=np.zeros(N), cost_bps=5.0, n_trials=1,
        trial_sharpe_variance=1 / N, family_size=1, fate_policy=FatePolicy(n_boot=499))
    assert checks.decides and checks.would_change_decision


def test_a_version_of_the_run_goes_with_its_fate_rule():
    assert ExplorationPolicy().version == "exploration/6"
    assert ExplorationPolicy().fate.version == "paper-fate/6"
    assert ExplorationPolicy(version="exploration/4").fate == FatePolicy(version="paper-fate/4")
    three = ExplorationPolicy(version="exploration/3")
    assert three.fate == FatePolicy(version="paper-fate/3")
    # The dump as main wrote it before paper-fate/4 existed; run digests hash it.
    assert json.dumps(three.model_dump(mode="json"), sort_keys=True) == THREE
    for run, fate in (("exploration/3", "paper-fate/4"), ("exploration/4", "paper-fate/3"),
                      ("exploration/2", "paper-fate/4"), ("exploration/4", "paper-fate/6"),
                      ("exploration/5", "paper-fate/6"), ("exploration/6", "paper-fate/5")):
        with pytest.raises(ValueError, match="does not go with"):
            ExplorationPolicy(version=run, fate=FatePolicy(version=fate))


THREE = (
    '{"alpha": 0.05, "blend_weight": 0.1, "bucket_block_days": 5, "fate": {"alpha": 0.05, "bl'
    'ock_days": 21, "check_not_run": "blocks", "cost_stress_multiplier": 2.0, "dsr_min": 0.95'
    ', "integrate_weight": 0.1, "max_corr_independent": 0.5, "max_drawdown_worsening": 0.02, '
    '"min_holdout_days": 252, "n_boot": 2000, "overlay_growth_margin": 0.005, "seed": 0, "ver'
    'sion": "paper-fate/3"}, "max_corr_complement": 0.5, "max_drawdown_worsening": 0.02, "min'
    '_bucket_days": 63, "n_boot": 2000, "redundant_corr": 0.8, "seed": 0, "tail_quantile": 0.'
    '1, "version": "exploration/3"}')
