"""The trading a flow reports must be enough for the positions it held.

Every series is made up from a seed; no market data.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from reflexive.exploration.policy import ExplorationPolicy
from reflexive.research.papers.fates import Fate, FatePolicy, assess, decide_family
from reflexive.research.papers.simulation import (
    SimplestRule,
    SimulatedEvaluator,
    build_world,
)
from reflexive.research.papers.skill import apply_checks, run_skill_checks
from reflexive.research.registry import Candidate
from reflexive.research.skill_checks import least_trading
from tests import test_exploration_module as em
from tests import test_stand_ins as ts
from tests.test_news_sources_and_scoring import NEWS_TARGET, _idea

N, NAMES = ts.N, ts.NAMES
BEFORE = ExplorationPolicy(version="exploration/5", n_boot=499,
                           fate=FatePolicy(version="paper-fate/5", n_boot=499))
ALLOWED = ExplorationPolicy(n_boot=499, fate=FatePolicy(n_boot=499, check_not_run="allowed"))
MISSING = ("no_change", "shuffled", "simplest")


def _busy(seed=0, edge=0.0018):
    """New positions every day, with an edge that 5 bps a side eats up."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 1, (N, 4))
    w /= np.abs(w).sum(axis=1, keepdims=True)
    return w, rng.normal(0, 0.004, (N, 4)) + edge * w


def _verdict(w, r, told, policy=ts.POLICY, monkeypatch=None):
    spec = em._spec(universe=NAMES)
    returns = em._returns(spec.spec_id, "candidate", (w * r).sum(axis=1), spec=spec,
                          turnover=told).model_copy(update={"cost_bps": 5.0})
    monkeypatch.setattr(ts, "_returns", lambda *a, **k: returns)
    return ts._run(w, r, policy=policy).verdicts[0]


def _least(w, r, dates, names):
    return least_trading(np.array(w, dtype=float), np.array(r, dtype=float), dates=dates,
                         instruments=names).tolist()


# -- the statistic -------------------------------------------------------------------

def test_the_smaller_of_two_ways_to_count_is_taken():
    days = ("2026-01-05", "2026-01-06", "2026-01-07")
    # Half in a name that doubles: it is two thirds of the book by the evening.
    r = [[1.0], [0.0], [0.0]]
    assert _least([[0.5], [2 / 3], [2 / 3]], r, days, ("A",)) == pytest.approx([0, 0, 0])
    assert _least([[0.5], [0.5], [0.5]], r, days, ("A",)) == pytest.approx([0, 0, 0])
    assert _least([[0.5], [0.0], [-0.4]], r, days, ("A",)) == pytest.approx([0, 0.5, 0.4])


def test_the_first_day_and_days_after_a_gap_say_nothing():
    w = [[1.0], [0.0], [1.0], [0.0]]
    r = [[0.0]] * 4
    friday_to_monday = ("2026-01-08", "2026-01-09", "2026-01-12", "2026-01-13")
    assert _least(w, r, friday_to_monday, ("A",)) == [0, 1, 1, 1]
    wednesday_left_out = ("2026-01-05", "2026-01-06", "2026-01-08", "2026-01-09")
    assert _least(w, r, wednesday_left_out, ("A",)) == [0, 1, 0, 1]
    assert _least([[1.0]], [[0.0]], ("2026-01-05",), ("A",)) == [0]


def test_moving_between_columns_of_one_instrument_is_not_a_trade():
    days, r = ("2026-01-05", "2026-01-06"), [[0.0, 0.0]] * 2
    bought_at_the_open_then_held = [[0.0, 1.0], [1.0, 0.0]]
    assert _least(bought_at_the_open_then_held, r, days, ("A", "A@open")) == [0, 0]
    assert _least(bought_at_the_open_then_held, r, days, ("A", "B")) == [0, 2]


def test_shapes_must_match():
    with pytest.raises(ValueError, match="must match the positions"):
        _least([[1.0], [0.0]], [[0.0], [0.0]], ("2026-01-05",), ("A",))


# -- what it does to a verdict ----------------------------------------------------------

@pytest.mark.parametrize("share", [0.0, 0.5, 0.95])
def test_trading_that_is_reported_too_small_blocks_an_approval(share, monkeypatch):
    w, r = _busy(edge=0.004)  # large enough to pass even at its full cost
    told = share * em.traded(w)
    was = _verdict(w, r, told, BEFORE, monkeypatch)
    v = _verdict(w, r, told, monkeypatch=monkeypatch)
    assert was.decision == "candidate_for_approval"
    assert v.decision == "keep_watching" and not v.requires_human_approval
    assert v.skill_checks.missing == MISSING
    assert "trading cost is missing" in v.skill_checks.no_change.reason
    named = _verdict(w, r, told, ALLOWED, monkeypatch)
    assert named.decision == "candidate_for_approval"
    assert "SKILL_CHECK_NOT_RUN:no_change" in named.reason_codes


@pytest.mark.parametrize("seed", range(4))
def test_an_edge_that_cost_eats_up_no_longer_gets_through(seed, monkeypatch):
    w, r = _busy(seed)
    nothing = np.zeros(N)
    assert _verdict(w, r, nothing, BEFORE, monkeypatch).decision == "candidate_for_approval"
    assert _verdict(w, r, nothing, monkeypatch=monkeypatch).decision == "keep_watching"
    assert _verdict(w, r, em.traded(w), monkeypatch=monkeypatch).decision == "reject"


@pytest.mark.parametrize("how", ["weights", "drift", "drift after cost", "a day early", "more"])
def test_an_honest_flow_passes_however_it_counts(how, monkeypatch):
    w, r = _busy(edge=0.006)
    gross = (w * r).sum(axis=1, keepdims=True)
    plain = em.traded(w)
    cost = plain[:-1, None] * 5e-4 if how == "drift after cost" else 0.0
    held = w[:-1] * (1 + r[:-1]) / (1 + gross[:-1] - cost)
    drift = np.r_[0.0, np.abs(w[1:] - held).sum(axis=1)]
    told = {"weights": plain, "a day early": np.r_[plain[1:], 0.0], "more": 1.1 * plain}
    v = _verdict(w, r, told.get(how, drift), monkeypatch=monkeypatch)
    assert v.decision == "candidate_for_approval" and v.skill_checks.missing == ()


def test_honest_trading_is_judged_as_by_the_version_before(monkeypatch):
    for seed in range(6):
        w, r = _busy(seed, edge=(0.0, 0.0018, 0.004)[seed % 3])
        was, v = (_verdict(w, r, em.traded(w), p, monkeypatch) for p in (BEFORE, ts.POLICY))
        assert (v.decision, v.reason_codes) == (was.decision, was.reason_codes)
        assert v.skill_checks == was.skill_checks


def test_the_daily_paper_run_is_stopped_too():
    w, r = _busy(edge=0.004)
    spec = em._spec(universe=NAMES)
    panel = ts._panel(w, r, spec)

    def fate(told, version="paper-fate/6"):
        policy = FatePolicy(version=version, n_boot=499)
        ev = ts._bundle((w * r).sum(axis=1)).model_copy(
            update={"turnover": tuple(map(float, told)), "cost_bps": 5.0})
        rec = decide_family([assess(ev, n_trials=1, trial_sharpe_variance=1 / N, policy=policy)],
                            policy=policy, now=em.NOW)[0]
        return apply_checks(rec, run_skill_checks(
            decision=rec.fate.value, approving=rec.fate != Fate.DISCARD, otherwise="discard",
            dates=ev.dates, gross=ev.gross, turnover=ev.turnover, baseline=ev.baseline,
            cost_bps=ev.cost_bps, n_trials=1, trial_sharpe_variance=1 / N, family_size=1,
            fate_policy=policy, panel=panel, policy=ts.FAST))
    assert Fate.DISCARD not in (fate(em.traded(w)).fate, fate(np.zeros(N), "paper-fate/5").fate)
    stopped = fate(np.zeros(N))
    assert stopped.fate == Fate.DISCARD and not stopped.requires_human_approval
    assert stopped.reason_codes[0] == "SKILL_CHECK_NOT_RUN:no_change"


@pytest.mark.parametrize("target", [
    NEWS_TARGET, "reflexive.research.sandbox_candidates.ts_momentum.weights"])
def test_the_evaluators_own_count_is_enough(target):
    """Its evidence leaves out days without fresh news, so the positions have gaps."""
    days = pd.bdate_range("2025-01-01", "2026-12-16")
    rets = np.random.default_rng(0).normal(0, 0.01, (len(days), 3))
    close = pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=days, columns=["A", "B", "C"])
    world = build_world([], real_close=close, asof=date(2026, 12, 16), tickers=["A", "B", "C"],
                        mode="asof")
    fresh = np.random.default_rng(1).random(len(days)) < 0.8
    world = type(world)(**{**world.__dict__, "news_fresh": fresh})
    cand = Candidate(id="c", name="c", kind="strategy", target=target, params={})
    ev = SimulatedEvaluator(world, simplest=lambda _: SimplestRule("itself"))(cand, _idea("n1"))
    p = ev.skill_panel
    least = least_trading(p.positions, p.asset_returns, dates=p.dates, instruments=p.instruments)
    assert (np.asarray(ev.turnover) >= least - 1e-9).all()
    assert target == NEWS_TARGET or least.sum() > 0
