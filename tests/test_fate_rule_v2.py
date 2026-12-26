"""paper-fate/2: compounded value in step 5, and a path for risk overlays.

docs/FATE_VALUE_AND_RUST_CORE.md records the decision. All series here are
synthetic and generated from a seed; no market data.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date, timedelta

import numpy as np
import pytest

from reflexive.research.papers.fates import (
    EvidenceBundle,
    Fate,
    FatePolicy,
    OverlayComparator,
    assess,
    decide,
    decide_family,
)
from reflexive.research.selection_bias import (
    block_bootstrap_pvalue,
    holm_adjust,
    paired_block_bootstrap_pvalue,
)

N = 1260
D0 = date(2027, 1, 1)
DATES = tuple((D0 + timedelta(days=i)).isoformat() for i in range(N))
V1 = FatePolicy(version="paper-fate/1", n_boot=499)
V2 = FatePolicy(version="paper-fate/2", n_boot=499)


def _bundle(gross, *, main=None, baseline=None, turnover=0.0, comparator=None,
            comparator_turnover=0.0, cid="cand", cost_bps=5.0):
    n = len(gross)
    comp = None
    if comparator is not None:
        comp = OverlayComparator(
            name="plain-sizing", gross=tuple(float(x) for x in comparator),
            turnover=(float(comparator_turnover),) * n,
        )
    return EvidenceBundle(
        candidate_id=cid, paper_key="arxiv:2612.02999v1", holdout_start=DATES[0],
        dates=DATES[:n], gross=tuple(float(x) for x in gross),
        turnover=(float(turnover),) * n,
        baseline=tuple(float(x) for x in (baseline if baseline is not None else [0.0] * n)),
        main=tuple(float(x) for x in (main if main is not None else [0.0] * n)),
        cost_bps=cost_bps, overlay_comparator=comp,
    )


def _assess(ev, policy=V2):
    return assess(ev, n_trials=3, trial_sharpe_variance=0.01, policy=policy)


def _crash_world(seed, crash_mu=-0.004):
    """A book with persistent crash states (negative drift, high vol, fat tails)."""
    rng = np.random.default_rng(seed)
    state = np.zeros(N, dtype=int)
    for i in range(1, N):
        state[i] = state[i - 1] if rng.random() < 0.97 else 1 - state[i - 1]
    mu = np.where(state == 1, crash_mu, 0.0008)
    sd = np.where(state == 1, 0.025, 0.008)
    book = mu + sd * rng.standard_t(5, N) / np.sqrt(5 / 3)
    known = np.r_[0, state[:-1]]  # yesterday's state: known before the session
    return book, known


# -- versions and contracts ----------------------------------------------------

def test_default_is_v6_and_the_earlier_rules_stay_available():
    assert FatePolicy().version == "paper-fate/6"
    assert V1.version == "paper-fate/1" and V2.version == "paper-fate/2"
    with pytest.raises(ValueError):
        FatePolicy(version="paper-fate/9")
    # The setting is read from paper-fate/3 on: earlier policies dump as they always did.
    assert FatePolicy().model_dump()["check_not_run"] == "blocks"
    assert "check_not_run" not in V1.model_dump() and "check_not_run" not in V2.model_dump()
    with pytest.raises(ValueError, match="does not read check_not_run"):
        FatePolicy(version="paper-fate/2", check_not_run="allowed")


def test_v3_numbers_are_v2_numbers():
    """The checks come after: every statistic and the fate before them are unchanged."""
    rng = np.random.default_rng(4)
    book, known = _crash_world(0, crash_mu=-0.006)
    bundles = [_bundle(rng.normal(m, 0.008, N), cid=str(m)) for m in (0.0, 0.0008, 0.003)]
    bundles.append(_bundle(np.where(known == 1, 0.2, 1.0) * book, main=book, comparator=book,
                           turnover=0.0, cid="overlay"))
    v3 = FatePolicy(n_boot=499)
    two, three = (decide_family([_assess(b, policy=p) for b in bundles], policy=p, now="t")
                  for p in (V2, v3))
    assert {r.fate for r in two} >= {Fate.INTEGRATE, Fate.DISCARD}
    assert [r.model_copy(update={"policy_version": ""}) for r in two] \
        == [r.model_copy(update={"policy_version": ""}) for r in three]


def test_bundle_hash_is_unchanged_when_no_overlay_comparator():
    rng = np.random.default_rng(0)
    ev = _bundle(rng.normal(0, 0.01, 300))
    d = ev.model_dump(mode="json")
    d.pop("overlay_comparator")
    d.pop("skill_panel")
    d.pop("main_is_synthetic")
    d.pop("main_is_absent")
    d.pop("news_scoring")
    old = hashlib.sha256(
        json.dumps(d, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert ev.sha256() == old
    with_comp = _bundle(ev.gross, comparator=ev.gross)
    assert with_comp.sha256() != old


def test_overlay_comparator_must_be_aligned_and_realizable():
    with pytest.raises(ValueError, match="aligned"):
        EvidenceBundle(
            candidate_id="c", paper_key="p", holdout_start=DATES[0], dates=DATES[:3],
            gross=(0.0,) * 3, turnover=(0.0,) * 3, baseline=(0.0,) * 3, main=(0.0,) * 3,
            overlay_comparator=OverlayComparator(name="x", gross=(0.0,) * 2, turnover=(0.0,) * 2),
        )
    with pytest.raises(ValueError, match="-100%"):
        _bundle([0.0] * 3, comparator=[0.0, -1.5, 0.0])


def test_decide_refuses_an_assessment_made_under_another_version():
    a = _assess(_bundle(np.random.default_rng(1).normal(0, 0.01, 300)), policy=V1)
    with pytest.raises(ValueError, match="paper-fate/1"):
        decide(a, p_standalone_adj=1.0, p_incremental_adj=1.0, policy=V2)


# -- step 5 on compounded value -------------------------------------------------

def test_v1_step5_is_unchanged():
    rng = np.random.default_rng(2)
    net = rng.normal(0.0005, 0.01, 504)
    main = rng.normal(0.0002, 0.006, 504)
    a = _assess(_bundle(net, main=main, turnover=0.0), policy=V1)
    w = V1.integrate_weight
    ref = block_bootstrap_pvalue((1 - w) * main + w * net - main, block=V1.block_days,
                                 n_boot=V1.n_boot, seed=V1.seed + 1)
    assert a.p_incremental == ref["p_value"]
    assert "value_ratio_final" not in a.metrics


def test_v2_reports_compounded_holding_value():
    rng = np.random.default_rng(3)
    net = rng.normal(0.0005, 0.01, 504)
    main = rng.normal(0.0002, 0.006, 504)
    a = _assess(_bundle(net, main=main, turnover=0.0))
    w = V2.integrate_weight
    blended = (1 - w) * main + w * net
    m = a.metrics
    assert m["value_main_final"] == pytest.approx(np.prod(1 + main), rel=1e-10)
    assert m["value_blended_final"] == pytest.approx(np.prod(1 + blended), rel=1e-10)
    assert m["value_ratio_final"] == pytest.approx(
        np.prod(1 + blended) / np.prod(1 + main), rel=1e-10)
    ref = block_bootstrap_pvalue(np.log1p(blended) - np.log1p(main), block=V2.block_days,
                                 n_boot=V2.n_boot, seed=V2.seed + 1)
    assert a.p_incremental == ref["p_value"]
    assert m["log_growth_incremental"]["p_value"] == ref["p_value"]


def test_value_path_matches_the_simulation_holding_value():
    pd = pytest.importorskip("pandas")
    from reflexive.research.papers import simulation
    if not hasattr(simulation, "holding_value"):
        pytest.skip("holding_value not on this branch")
    rng = np.random.default_rng(4)
    gross = rng.normal(0.0004, 0.01, 400)
    turnover = rng.uniform(0, 0.5, 400)
    ev = _bundle(gross, main=gross - turnover * 5.0 / 1e4,
                 turnover=0.0)  # main is already net
    a = _assess(ev)
    value = simulation.holding_value(pd.Series(gross), pd.Series(turnover), 5.0)
    assert a.metrics["value_main_final"] == pytest.approx(float(value.iloc[-1]), rel=1e-10)


def test_v2_step5_does_not_credit_volatility_drag():
    """A positive mean return that loses money when compounded passes /1 and fails /2."""
    net = np.tile([0.5, -0.4], 252)  # arithmetic +5%/day, log growth -5%/day
    policy1 = FatePolicy(version="paper-fate/1", n_boot=499, integrate_weight=1.0)
    policy2 = FatePolicy(n_boot=499, integrate_weight=1.0)
    a1 = _assess(_bundle(net, turnover=0.0), policy=policy1)
    a2 = _assess(_bundle(net, turnover=0.0), policy=policy2)
    assert a1.p_incremental < 0.05
    assert a2.p_incremental > 0.5
    assert a2.metrics["value_ratio_final"] < 1e-6


# -- risk overlays ----------------------------------------------------------------

def test_v1_ignores_the_overlay_comparator():
    book, _ = _crash_world(0)
    a = _assess(_bundle(0.7 * book, comparator=book), policy=V1)
    assert a.p_overlay is None
    assert "overlay" not in a.metrics


def test_scaling_the_book_down_earns_no_overlay_credit():
    """Lower exposure cuts drawdown, but at matched volatility nothing is left."""
    book, _ = _crash_world(0)
    a = _assess(_bundle(0.7 * book, main=book, comparator=book, turnover=0.0))
    rec = decide_family([a], policy=V2)[0]
    om = rec.metrics["overlay"]
    assert om["drawdown_candidate"] > om["drawdown_comparator"]  # raw: shallower
    assert om["drawdown_gain_matched"] == pytest.approx(0.0, abs=1e-12)
    assert rec.fate == Fate.DISCARD
    assert "OVERLAY_DOWNSIDE_NOT_LOWER_AT_MATCHED_VOL" in rec.reason_codes


def test_overlay_that_cuts_exposure_ahead_of_crashes_is_credited():
    book, known = _crash_world(0, crash_mu=-0.006)
    overlay = np.where(known == 1, 0.2, 1.0) * book
    a = _assess(_bundle(overlay, main=book, comparator=book, turnover=0.0))
    rec = decide_family([a], policy=V2)[0]
    om = rec.metrics["overlay"]
    assert rec.fate == Fate.INTEGRATE
    assert rec.reason_codes == ("RISK_OVERLAY_LESS_DOWNSIDE_SAME_GROWTH",)
    assert rec.requires_human_approval and not rec.live_effect
    assert om["downside_semivariance_candidate"] < om["downside_semivariance_comparator_matched"]
    assert om["drawdown_gain_matched"] > 0
    assert rec.metrics["p_overlay_holm"] < 0.05
    # Not judged as a return strategy: no B1 or DSR reason codes.
    assert "NOT_BETTER_THAN_B1_BASELINE" not in rec.reason_codes


def test_overlay_that_gives_up_growth_is_not_credited():
    book, known = _crash_world(0, crash_mu=-0.006)
    leaky = np.where(known == 1, 0.2, 1.0) * book - 0.0015  # -38%/yr
    a = _assess(_bundle(leaky, main=book, comparator=book, turnover=0.0))
    rec = decide_family([a], policy=V2)[0]
    assert rec.fate == Fate.DISCARD
    assert "OVERLAY_GROWTH_SHORTFALL_NOT_RULED_OUT" in rec.reason_codes


def test_overlay_whose_trading_cost_eats_the_margin_is_cost_fragile():
    book, _ = _crash_world(1)
    # Same exposure as the comparator plus turnover: inside the 0.5%/yr margin
    # at 5 bps, outside it at the stressed 10 bps.
    a = _assess(_bundle(book, main=book, comparator=book, turnover=0.03))
    assert "COST_FRAGILE" in a.hard_fail
    rec = decide_family([a], policy=V2)[0]
    assert rec.fate == Fate.DISCARD


def test_overlays_form_their_own_holm_family():
    book, known = _crash_world(0, crash_mu=-0.006)
    rng = np.random.default_rng(9)
    good = _bundle(np.where(known == 1, 0.2, 1.0) * book, main=book, comparator=book,
                   cid="good")
    scaled = _bundle(0.7 * book, main=book, comparator=book, cid="scaled")
    strategy = _bundle(rng.normal(0.0003, 0.01, N), main=book, cid="strategy")
    assessments = [_assess(x) for x in (good, strategy, scaled)]
    recs = {r.candidate_id: r for r in decide_family(assessments, policy=V2)}
    expected = holm_adjust([assessments[0].p_overlay, assessments[2].p_overlay])
    assert recs["good"].metrics["p_overlay_holm"] == expected[0]
    assert recs["scaled"].metrics["p_overlay_holm"] == expected[1]
    assert "p_overlay_holm" not in recs["strategy"].metrics
    # The strategy's standalone family holds only itself.
    assert recs["strategy"].metrics["p_standalone_holm"] == assessments[1].p_standalone


def test_unrelated_sizing_is_rarely_credited():
    """Size check: sizing that ignores the crash state should pass about alpha of the time."""
    credited = 0
    for seed in range(40):
        book, _ = _crash_world(100 + seed)
        rng = np.random.default_rng(500 + seed)
        other = np.zeros(N, dtype=int)
        for i in range(1, N):
            other[i] = other[i - 1] if rng.random() < 0.97 else 1 - other[i - 1]
        overlay = np.where(other == 1, 0.2, 1.0) * book
        a = _assess(_bundle(overlay, main=book, comparator=book, turnover=0.0),
                    policy=FatePolicy(n_boot=199))
        credited += decide_family([a], policy=FatePolicy(n_boot=199))[0].fate == Fate.INTEGRATE
    assert credited <= 6  # 15%; expected about 2 at a 5% gate


# -- paired bootstrap helper ------------------------------------------------------

def test_paired_bootstrap_basics():
    x = np.random.default_rng(5).normal(0, 0.01, 300)

    def gap(a, b):
        return float(np.mean(a - b))

    assert paired_block_bootstrap_pvalue(x, x, gap, n_boot=199)["p_value"] == 1.0
    assert paired_block_bootstrap_pvalue(x + 0.01, x, gap, n_boot=199)["p_value"] < 0.01
    short = paired_block_bootstrap_pvalue(x[:30], x[:30], gap, block=21, n_boot=199)
    assert short["p_value"] == 1.0 and short["note"] == "too few observations"
    with pytest.raises(ValueError, match="aligned"):
        paired_block_bootstrap_pvalue(x, x[:-1], gap)
