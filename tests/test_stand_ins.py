"""A missing baseline or main book can be filled in; nothing passes because of it.

Every series is made up from a seed; no market data.
"""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from reflexive.exploration.explore import explore
from reflexive.exploration.policy import ExplorationPolicy
from reflexive.exploration.stand_ins import baseline_from_positions, synthetic_book
from reflexive.exploration.verdict import ExplorationVerdict
from reflexive.research.papers import approval
from reflexive.research.papers.errors import EvaluationRejected
from reflexive.research.papers.fates import (
    EvidenceBundle,
    Fate,
    FatePolicy,
    assess,
    decide_family,
)
from reflexive.research.papers.provider_evaluator import (
    ProviderEvaluator,
    load_provider_world,
)
from reflexive.research.papers.simulation import (
    SimplestRule,
    equal_weight,
    portfolio_series,
)
from reflexive.research.registry import Candidate
from reflexive.research.skill_contracts import SimplestInput, SkillPanel, SkillPolicy
from reflexive.research.stand_in_contracts import StandIns
from reflexive.research.stand_ins import synthetic_holdings
from tests import test_exploration_module as em
from tests import test_paper_provider_evaluator as pe

N, NAMES = em.N_DAYS, ("AAA", "BBB", "CCC", "DDD")
FAST = SkillPolicy(n_boot=499, max_shifts=199)
POLICY = ExplorationPolicy(n_boot=499, fate=FatePolicy(n_boot=499))
ON = StandIns()
NOISE = SimplestInput(description="an unrelated input", turnover=(0.0,) * N,
                      gross=tuple(np.random.default_rng(7).normal(0, 0.01, N).tolist()))


def _world(seed=0, edge=0.03, tilt=0.0):
    rng = np.random.default_rng(seed)
    w = np.zeros((N, 4))
    for t in range(1, N):
        w[t] = 0.95 * w[t - 1] + 0.3 * rng.normal(0, 1, 4)
    w = w / (np.abs(w).sum(axis=1, keepdims=True) + 1e-9)
    r = rng.normal(0.0003, 0.01, (N, 4)) + edge * w
    return w + tilt, r


def _panel(w, r, spec, *, simplest=NOISE, names=NAMES):
    def rows(a):
        return tuple(map(tuple, np.asarray(a, dtype=float).tolist()))
    return SkillPanel(strategy_id=spec.spec_id, spec_sha256=spec.sha256(), dates=em.DATES,
                      instruments=names, positions=rows(w), asset_returns=rows(r),
                      simplest=simplest)


def _returns(w, r, spec, kind="post_publication_oos"):
    return em._returns(spec.spec_id, "candidate", (w * r).sum(axis=1), spec=spec, kind=kind,
                       turnover=em.traded(w))


def _run(w, r, *, stand_ins=ON, panel=True, simplest=NOISE, names=NAMES, gross=None,
         policy=POLICY, kind="post_publication_oos", **kw):
    spec, digest = em._spec(universe=NAMES), em._digest()
    returns = (_returns(w, r, spec, kind) if gross is None
               else em._returns(spec.spec_id, "candidate", gross, spec=spec))
    return explore(
        asof=date(2026, 12, 23), specs=[spec], digests={digest.paper.key: digest},
        paper_texts={digest.paper.key: em.PAPER_TEXT}, run_backtest=lambda s: returns,
        policy=policy, now=em.NOW, skill_policy=FAST, stand_ins=stand_ins,
        skill_panels={spec.spec_id: _panel(w, r, spec, simplest=simplest, names=names)}
        if panel else None, **kw)


def _supplied(w):
    """A baseline and a book that a flow brings itself."""
    rng = np.random.default_rng(11)
    return {"baseline": em._returns("b1", "baseline", np.zeros(N), turnover=0.0),
            "production": [em._prod("prod-macro", rng.normal(0.0002, 0.006, N))]}


# -- what is filled ----------------------------------------------------------------

def test_the_baseline_is_the_same_one_the_paper_evaluators_use():
    w, r = _world(tilt=0.2)
    spec = em._spec(universe=NAMES)
    b = baseline_from_positions(_returns(w, r, spec), _panel(w, r, spec), ON)
    close = pd.DataFrame(100 * np.cumprod(1 + r, axis=0), pd.DatetimeIndex(em.DATES), NAMES)
    gross, _ = portfolio_series(equal_weight(close, float(w.sum(axis=1).mean())), close)
    np.testing.assert_allclose(b.gross[1:], gross.to_numpy()[1:], atol=1e-12)
    assert (b.role, b.cost_bps, sum(b.turnover)) == ("baseline", 1.0, 0.0)
    w = w - w.mean(axis=0)
    neutral = baseline_from_positions(_returns(w, r, spec), _panel(w, r, spec), ON)
    assert not any(neutral.gross)  # cash


def test_the_book_is_the_synthetic_holdings_in_the_same_instruments():
    w, r = _world()
    spec = em._spec(universe=NAMES)
    p = synthetic_book(_returns(w, r, spec), _panel(w, r, spec), StandIns(seed=4), now=em.NOW)
    held = synthetic_holdings(pd.DatetimeIndex(em.DATES), NAMES, seed=4).to_numpy()
    np.testing.assert_allclose(p.returns.gross, (held * r).sum(axis=1), atol=1e-12)
    assert p.synthetic and p.returns.evidence_kind == "synthetic"


def test_a_run_without_baseline_or_book_works_and_says_what_was_filled():
    v = (report := _run(*_world())).verdicts[0]
    assert v.decision == "candidate_for_approval" and v.requires_human_approval
    assert [(s.fills, s.kind) for s in v.stand_ins] \
        == [("baseline", "derived"), ("main_book", "synthetic")]
    assert v.reason_codes == ("STANDALONE_EDGE", "SYNTHETIC_MAIN_BOOK")
    assert v.unconditional["fate"] == "keep_independent" and v.unconditional["main_is_synthetic"]
    assert "main book was made up" in v.headline
    assert v.production == () and "overlay" not in {p.mutation for p in report.proposals}
    again = ExplorationVerdict.model_validate_json(v.model_dump_json())
    assert again == v and again.sha256() == v.sha256()


def test_only_what_is_missing_is_filled():
    w, r = _world()
    given = _supplied(w)
    full, none = _run(w, r, **given), _run(w, r, stand_ins=None, **given)
    assert full.verdicts == none.verdicts and full.verdicts[0].stand_ins == ()
    assert "stand_ins" not in full.verdicts[0].model_dump(mode="json")
    v = _run(w, r, baseline=given["baseline"]).verdicts[0]
    assert [s.fills for s in v.stand_ins] == ["main_book"]
    v = _run(w, r, production=given["production"]).verdicts[0]
    assert [s.fills for s in v.stand_ins] == ["baseline"]
    assert v.reason_codes == ("IMPROVES_MAIN_FLOW",) and len(v.production) == 1


# -- what never passes because of it -------------------------------------------------

@pytest.mark.parametrize(("kw", "missing"), [
    ({"simplest": None}, ("simplest",)),
    ({"panel": False, "baseline": em._returns("b1", "baseline", np.zeros(N), turnover=0.0)},
     ("no_change", "shuffled", "simplest"))])
def test_a_check_that_was_not_run_still_blocks(kw, missing):
    v = _run(*_world(), **kw).verdicts[0]
    assert v.skill_checks.missing == missing and v.decision == "keep_watching"
    assert set(v.reason_codes) >= {f"SKILL_CHECK_NOT_RUN:{n}" for n in missing}
    assert not v.requires_human_approval


def test_the_made_up_holdings_cannot_pose_as_the_strategys_positions():
    w, r = _world()
    held = synthetic_holdings(pd.DatetimeIndex(em.DATES), NAMES).to_numpy()
    v = _run(held, r, gross=(w * r).sum(axis=1), **_supplied(w)).verdicts[0]
    assert v.skill_checks.missing == ("no_change", "shuffled", "simplest")
    assert "do not add up" in v.skill_checks.no_change.reason and v.decision == "keep_watching"
    with pytest.raises(ValueError, match="do not add up"):
        _run(held, r, gross=(w * r).sum(axis=1))


def test_positions_for_only_the_good_days_do_not_shorten_the_evidence():
    w, r = _world()
    spec, given = em._spec(universe=NAMES), _supplied(w)
    full = _panel(w, r, spec)
    half = SkillPanel(**{**{k: getattr(full, k) for k in SkillPanel.model_fields},
                         "dates": full.dates[252:], "positions": full.positions[252:],
                         "asset_returns": full.asset_returns[252:], "simplest": None})
    digest, returns = em._digest(), _returns(w, r, spec)

    def run(**kw):
        return explore(
            asof=date(2026, 12, 23), specs=[spec], digests={digest.paper.key: digest},
            paper_texts={digest.paper.key: em.PAPER_TEXT}, run_backtest=lambda s: returns,
            policy=POLICY, now=em.NOW, skill_policy=FAST, stand_ins=ON,
            skill_panels={spec.spec_id: half}, **kw).verdicts[0]
    v = run(baseline=given["baseline"])
    assert v.n_days == N and v.stand_ins == () and v.decision == "keep_watching"
    assert v.skill_checks.missing == ("no_change", "shuffled", "simplest")
    with pytest.raises(ValueError, match="cover every day"):
        run()


@pytest.mark.parametrize("tilt", [0.0, 0.25])
@pytest.mark.parametrize("edge", [0.0, 0.03])
def test_no_draw_of_the_made_up_book_moves_a_verdict(edge, tilt):
    # With the tilt the strategy looks like the long-only book it is held against.
    w, r = _world(edge=edge, tilt=tilt)
    seen = {(v.decision, v.reason_codes) for seed in range(6)
            for v in _run(w, r, stand_ins=StandIns(seed=seed)).verdicts}
    assert len(seen) == 1
    assert (next(iter(seen))[0] == "candidate_for_approval") == (edge > 0)


def test_synthetic_evidence_stays_insufficient():
    v = _run(*_world(), kind="synthetic").verdicts[0]
    assert v.decision == "insufficient_evidence" and v.reason_codes[0] == "SYNTHETIC_EVIDENCE"


def test_a_book_a_flow_marks_as_made_up_is_treated_the_same():
    w, r = _world()
    given = _supplied(w)
    book = [p.model_copy(update={"synthetic": True}) for p in given["production"]]
    v = _run(w, r, stand_ins=None, baseline=given["baseline"], production=book).verdicts[0]
    assert [s.fills for s in v.stand_ins] == ["main_book"] and v.production == ()
    assert v.reason_codes == ("STANDALONE_EDGE", "SYNTHETIC_MAIN_BOOK")
    with pytest.raises(ValueError, match="not a mix"):
        _run(w, r, baseline=given["baseline"],
             production=[*book, em._prod("prod-real", np.zeros(N))])


# -- when it refuses -------------------------------------------------------------------

def test_a_missing_baseline_needs_the_setting_the_positions_and_the_whole_universe():
    w, r = _world()
    with pytest.raises(ValueError, match="no baseline for specs"):
        _run(w, r, stand_ins=None)
    with pytest.raises(ValueError, match="needs its skill panel"):
        _run(w, r, panel=False)
    with pytest.raises(ValueError, match="every instrument"):  # only the names it chose
        _run(w, r, names=("AAA", "BBB", "CCC", "XXX"))
    assert _run(w, r, names=("AAA@open", "BBB", "CCC", "DDD")).verdicts[0].stand_ins


# -- the daily paper run ----------------------------------------------------------------

def _bundle(gross, **kw):
    main = np.random.default_rng(3).normal(0.0002, 0.006, N) if "main" not in kw else kw.pop("main")
    return EvidenceBundle(
        candidate_id="c", paper_key="p", holdout_start=em.DATES[0], dates=em.DATES,
        gross=tuple(map(float, gross)), turnover=(0.0,) * N, baseline=(0.0,) * N,
        main=tuple(map(float, main)), **kw)


def test_a_made_up_main_book_neither_integrates_nor_makes_redundant():
    x = np.random.default_rng(5).normal(0.0015, 0.006, N)
    policy = FatePolicy(n_boot=499)

    def fate(ev):
        a = assess(ev, n_trials=1, trial_sharpe_variance=1 / N, policy=policy)
        return decide_family([a], policy=policy, now=em.NOW)[0]
    assert fate(_bundle(x)).fate == Fate.INTEGRATE
    assert fate(_bundle(x, main=x * 1.0001)).reason_codes == ("REDUNDANT_WITH_MAIN",)
    for main in ({}, {"main": x * 1.0001}):
        rec = fate(_bundle(x, main_is_synthetic=True, **main))
        assert rec.fate == Fate.KEEP_INDEPENDENT and rec.metrics["main_is_synthetic"]
        assert rec.reason_codes == ("STANDALONE_EDGE", "SYNTHETIC_MAIN_BOOK")
    no = fate(_bundle(x - x.mean(), main_is_synthetic=True))
    assert no.fate == Fate.DISCARD and "SYNTHETIC_MAIN_BOOK" not in no.reason_codes
    assert _bundle(x).sha256() != _bundle(x, main_is_synthetic=True).sha256()


def test_nothing_judged_beside_a_made_up_book_enters_the_main_flow():
    rec = decide_family([assess(_bundle(np.full(N, 0.001)), n_trials=1,
                                trial_sharpe_variance=1 / N)], now=em.NOW)[0]
    rec = rec.model_copy(update={"fate": Fate.INTEGRATE, "metrics": {"main_is_synthetic": True}})
    with pytest.raises(PermissionError, match="made-up main book"):
        approval.integrate_into_main(rec, None, None, None)


def test_provider_prices_can_run_without_a_holdings_dataset():
    def load(name, **kw):
        return load_provider_world(pe._provider(), prices_dataset="closes",
                                   holdings_dataset=name, asof=pe.ASOF, **kw)
    with pytest.raises(EvaluationRejected) as off:
        load(None)
    with pytest.raises(EvaluationRejected) as wrong_name:  # named but missing: never replaced
        load("positions", stand_ins=ON)
    assert off.value.reason_codes == wrong_name.value.reason_codes == ("DATASET_MISSING",)
    world, real = load(None, stand_ins=ON), load("holdings")
    pd.testing.assert_frame_equal(world.close, real.close)
    assert world.provenance["synthetic_holdings"] and "synthetic_holdings" not in real.provenance
    steps = [s["transform_id"] for s in world.provenance["lineage"]["steps"]]
    assert "synthetic-holdings" in steps and "align-holdings" not in steps
    assert "synthetic-holdings" not in json.dumps(real.provenance)
    ev, was = (ProviderEvaluator(x)(pe._cand(), pe._idea()) for x in (world, real))
    assert ev.main_is_synthetic and not was.main_is_synthetic
    assert (ev.gross, ev.baseline) == (was.gross, was.baseline) and ev.main != was.main

    def follows_the_book(close, holdings):
        return holdings

    def prices_only(close):
        return equal_weight(close)
    fns = {"book": follows_the_book, "prices": prices_only}
    for target, plain in (("book", None), ("prices", "book")):
        with pytest.raises(EvaluationRejected) as exc:
            ProviderEvaluator(world, resolver=fns.get, simplest=lambda _, p=plain: (
                SimplestRule("a plain input", p) if p else None))(
                Candidate(id="C-2", name="n", kind="strategy", target=target, params={}),
                pe._idea())
        assert exc.value.reason_codes == ("HOLDINGS_NOT_PROVIDED",)
