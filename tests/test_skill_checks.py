"""The four fake-skill checks: right answers on worlds where the truth is known,
and what they do to an approval.

Every series is made up from a seed; no market data.
"""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pytest

from reflexive.exploration.explore import explore
from reflexive.exploration.policy import ExplorationPolicy
from reflexive.research.model_training import PretrainedModel
from reflexive.research.papers.fates import FatePolicy
from reflexive.research.papers.skill import check_codes, run_skill_checks
from reflexive.research.skill_checks import (
    beyond,
    block_mean_error,
    held_still,
    signal_part,
    slide_pvalue,
    smallest_visible_gain,
    volatility_scale,
)
from reflexive.research.skill_contracts import SimplestInput, SkillPanel, SkillPolicy
from tests import test_exploration_module as em

N, M = 504, 4
FAST = SkillPolicy(n_boot=499, max_shifts=199)
POLICY = ExplorationPolicy(n_boot=499, fate=FatePolicy(n_boot=499))
ALLOWED = ExplorationPolicy(n_boot=499, fate=FatePolicy(n_boot=499, check_not_run="allowed"))
BEFORE = ExplorationPolicy(version="exploration/2", n_boot=499,
                           fate=FatePolicy(version="paper-fate/2", n_boot=499))
WHOLE = SimplestInput(description="its own trend", is_whole_signal=True)


def _world(seed=0, edge=0.0, m=M, n=N):
    """Slow positions, noisy returns; ``edge`` links tomorrow's return to today's position."""
    rng = np.random.default_rng(seed)
    w = np.zeros((n, m))
    shock = rng.normal(0, 1, (n, m))
    for t in range(1, n):
        w[t] = 0.95 * w[t - 1] + 0.3 * shock[t]
    w /= np.abs(w).sum(axis=1, keepdims=True) + 1e-9
    r = rng.normal(0, 0.01, (n, m)) + edge * w
    return w, r


def _tuples(a):
    return tuple(map(tuple, np.asarray(a, dtype=float).tolist()))


def _panel(w, r, simplest=None, dates=em.DATES, spec=None, sid="news-tone-ls"):
    return SkillPanel(strategy_id=sid, spec_sha256=spec.sha256() if spec else "", dates=dates,
                      instruments=tuple(f"A{j}" for j in range(w.shape[1])),
                      positions=_tuples(w), asset_returns=_tuples(r), simplest=simplest)


def _checks(w, r, *, simplest=None, **kw):
    n = len(w)
    args = {
        "decision": "candidate_for_approval", "approving": True, "otherwise": "keep_watching",
        "dates": em.DATES[:n], "gross": (w * r).sum(axis=1), "turnover": em.traded(w),
        "baseline": np.zeros(n), "cost_bps": 5.0,
        "n_trials": 1, "trial_sharpe_variance": 1 / n, "family_size": 1,
        "fate_policy": FatePolicy(), "policy": FAST,
    }
    if "panel" not in kw:
        args["panel"] = _panel(w, r, simplest, em.DATES[:n])
    return run_skill_checks(**{**args, **kw})


def _plain(net, text="yesterday's return only"):
    return SimplestInput(description=text, gross=tuple(map(float, net)),
                         turnover=(0.0,) * len(net))


# -- the statistics ---------------------------------------------------------------

def test_gross_splits_into_sitting_still_and_the_signal():
    w, r = _world()
    np.testing.assert_allclose(held_still(w, r) + signal_part(w, r), (w * r).sum(axis=1),
                               atol=1e-15)


def test_sliding_keeps_whole_days_and_ignores_a_fixed_mix():
    w, r = _world(edge=0.02)
    tilt = np.array([0.4, 0.3, 0.0, -0.1])
    assert slide_pvalue(w + tilt, r) == pytest.approx(slide_pvalue(w, r))
    assert slide_pvalue(w, r) == slide_pvalue(w, r)  # nothing random


def test_slow_noise_is_not_mistaken_for_skill():
    # Positions that barely turn over, with volatility that clusters: the case
    # where shuffling single days would call luck a signal.
    hits = 0
    for seed in range(200):
        w, r = _world(seed, m=2, n=300)
        vol = np.exp(np.convolve(np.random.default_rng(seed + 999).normal(0, 0.3, 300),
                                 np.ones(20) / 4, "same"))
        hits += slide_pvalue(w, r * vol[:, None], max_shifts=99)["p_value"] < 0.05
    assert hits <= 20  # 5% expected, 10 of 200; 20 is over three standard errors


def test_standard_error_matches_the_resampled_one():
    x = np.convolve(np.random.default_rng(4).normal(0, 0.01, 1300), np.ones(5) / 5, "valid")
    rng = np.random.default_rng(1)
    n, b = len(x), 21
    k = n // b
    starts = rng.integers(0, n - b + 1, (4000, k))
    sums = np.convolve(x, np.ones(b), "valid")[starts].sum(axis=1) / (k * b)
    assert block_mean_error(x, b) == pytest.approx(sums.std(), rel=0.05)
    gain = smallest_visible_gain(x, block=b, alpha=0.05, power=0.8)
    assert gain == pytest.approx((1.6449 + 0.8416) * block_mean_error(x, b) * 252, rel=1e-3)


def test_volatility_scale_of_an_input_that_never_trades_is_cash():
    assert volatility_scale([0.01, -0.01, 0.02], [0.0, 0.0, 0.0]) == 0.0


def test_what_is_left_beyond_a_plain_input():
    rng = np.random.default_rng(2)
    plain, own = rng.normal(0.001, 0.01, 2000), rng.normal(0, 0.01, 2000)
    rest, share = beyond(0.7 * plain + own, plain)
    assert share == pytest.approx(0.7, abs=0.05)
    assert abs(np.corrcoef(rest, plain)[0, 1]) < 1e-9
    against, none = beyond(own - 0.7 * plain, plain)
    assert none == 0.0 and against == pytest.approx(own - 0.7 * plain)
    assert beyond(own, np.zeros(2000))[1] == 0.0


# -- the four answers -------------------------------------------------------------

def test_a_real_signal_passes_and_keeps_its_decision():
    w, r = _world(edge=0.03)
    c = _checks(w, r, simplest=_plain(np.random.default_rng(7).normal(0, 0.01, N)))
    assert (c.no_change.status, c.shuffled.status, c.simplest.status) == ("passed",) * 3
    assert c.failed == () and not c.would_change_decision
    assert c.decision_if_checks_decided == "candidate_for_approval"


def test_a_good_mix_held_all_along_is_not_a_signal():
    w, r = _world(seed=3)
    w = np.array([0.7, 0.1, 0.1, 0.1]) + 0.05 * w
    r[:, 0] += 0.002  # the first name simply does well
    c = _checks(w, r, simplest=_plain(np.zeros(N)))
    assert "no_change" in c.failed and "shuffled" in c.failed
    assert c.simplest.status == "passed"  # it does beat holding nothing
    assert c.would_change_decision and c.decision_if_checks_decided == "keep_watching"


def test_positions_that_never_change_have_no_signal():
    _, r = _world(seed=3)
    c = _checks(np.tile([0.4, 0.3, 0.0, 0.3], (N, 1)), r + 0.001, simplest=_plain(np.zeros(N)))
    assert c.failed[:2] == ("no_change", "shuffled") and "never change" in c.shuffled.text


def test_one_plain_input_doing_the_work_is_caught():
    w, r = _world(edge=0.03)
    noise = np.random.default_rng(5).normal(0, 0.03, w.shape)
    c = _checks(w + noise, r, simplest=_plain((w * r).sum(axis=1)))
    assert c.no_change.status == c.shuffled.status == "passed"
    assert c.failed == ("simplest",)


def test_cost_counts_against_trading_on_the_signal():
    w, r = _world(edge=0.03)
    free = _checks(w, r, cost_bps=0.0).no_change
    dear = _checks(w, r, turnover=np.full(N, 2.0), cost_bps=50.0).no_change
    assert dear.gain_annual == pytest.approx(free.gain_annual - 2.0 * 0.005 * 252)
    assert dear.status == "failed"


def test_what_was_not_supplied_reads_not_run_and_blocks_an_approval_by_default():
    w, r = _world(edge=0.03)
    none = _checks(w, r, panel=None)
    assert none.missing == ("no_change", "shuffled", "simplest")
    assert none.smallest_effect.status == "measured"  # needs no positions
    assert none.would_change_decision
    unnamed = _checks(w, r)
    assert unnamed.missing == ("simplest",) and "no simplest input" in unnamed.simplest.reason
    lenient = FatePolicy(check_not_run="allowed")
    assert not _checks(w, r, fate_policy=lenient).would_change_decision
    whole = _checks(w, r, simplest=WHOLE)
    assert whole.simplest.status == "not_applicable" and not whole.would_change_decision


def test_positions_that_do_not_make_the_returns_are_refused():
    w, r = _world(edge=0.03)
    c = _checks(w, r, gross=(w * r).sum(axis=1) + 1e-4)
    assert "do not add up" in c.no_change.reason and c.no_change.status == "not_run"
    short = _checks(w, r, panel=_panel(w[:-1], r[:-1], dates=em.DATES[:-1]))
    assert "every day" in short.shuffled.reason


def test_an_overlay_and_a_no_are_left_alone():
    w, r = _world()
    c = _checks(w, r, overlay=True)
    assert {c.no_change.status, c.shuffled.status, c.simplest.status,
            c.smallest_effect.status} == {"not_applicable"}
    assert not c.would_change_decision
    no = _checks(w, r, decision="reject", approving=False)
    assert no.failed and no.decision_if_checks_decided == "reject"
    assert not no.would_change_decision


def test_a_bigger_batch_and_more_noise_need_a_bigger_effect():
    w, r = _world()
    one, ten = (_checks(w, r, cost_bps=0.0, family_size=k).smallest_effect for k in (1, 10))
    loud = _checks(w, 3 * r, cost_bps=0.0).smallest_effect
    assert ten.gain_annual > one.gain_annual and ten.sharpe_annual == one.sharpe_annual
    assert loud.gain_annual == pytest.approx(3 * one.gain_annual)


def test_panel_rules():
    w, r = _world(n=5)
    ok = _panel(w, r, dates=em.DATES[:5])
    assert SkillPanel.model_validate_json(ok.model_dump_json()).sha256() == ok.sha256()
    with pytest.raises(ValueError, match="one row per date"):
        _panel(w[:4], r, dates=em.DATES[:5])
    with pytest.raises(ValueError, match="no second series"):
        SimplestInput(description="itself", is_whole_signal=True, gross=(0.1,), turnover=(0.0,))
    with pytest.raises(ValueError, match="set is_whole_signal"):
        SimplestInput(description="itself")


def test_a_failed_check_stops_an_approval_whatever_the_setting_for_missing_ones():
    w, r = _world(seed=3)
    w = np.array([0.7, 0.1, 0.1, 0.1]) + 0.05 * w
    r[:, 0] += 0.002
    for setting in ("blocks", "allowed"):
        c = _checks(w, r, fate_policy=FatePolicy(check_not_run=setting))
        assert c.failed and c.missing == ("simplest",) and c.would_change_decision
        assert check_codes(c)[0] == "SKILL_CHECK_FAILED:no_change"


# -- on a verdict -----------------------------------------------------------------

def _verdict(w, r, spec=None, panels=True, simplest=None, policy=POLICY, exposure=None):
    spec = spec or em._spec()
    digest = em._digest()
    returns = em._returns(spec.spec_id, "candidate", (w * r).sum(axis=1), spec=spec,
                               turnover=em.traded(w))
    rng = np.random.default_rng(11)
    return explore(
        asof=date(2026, 12, 23), specs=[spec], digests={digest.paper.key: digest},
        paper_texts={digest.paper.key: em.PAPER_TEXT}, run_backtest=lambda s: returns,
        baseline=em._returns("b1", "baseline", np.zeros(N), turnover=0.0),
        production=[em._prod("prod-macro", rng.normal(0.0002, 0.006, N))],
        conditions=[em._conditions()], policy=policy, now=em.NOW,
        skill_panels={spec.spec_id: _panel(w, r, simplest, spec=spec)} if panels else None,
        skill_policy=FAST,
    ).verdicts[0]


def _good_mix():
    w, r = _world(seed=3)
    w = np.array([0.7, 0.1, 0.1, 0.1]) + 0.05 * w
    r = r / 2
    r[:, 0] += 0.002
    return w, r


def test_a_failed_check_turns_an_approval_into_keep_watching():
    w, r = _good_mix()
    before, now = (_verdict(w, r, simplest=WHOLE, policy=p) for p in (BEFORE, POLICY))
    assert before.decision == "candidate_for_approval" and before.requires_human_approval
    assert before.skill_checks.would_change_decision and not before.skill_checks.decides
    assert now.decision == "keep_watching" == now.skill_checks.decision_if_checks_decided
    assert now.skill_checks.decides and not now.requires_human_approval
    assert now.reason_codes == (
        "SKILL_CHECK_FAILED:no_change", "SKILL_CHECK_FAILED:shuffled", *before.reason_codes)
    assert "fake-skill check" in now.headline
    assert now.unconditional["fate"] == before.unconditional["fate"]  # the fate before the checks
    again = type(now).model_validate_json(now.model_dump_json())
    assert again.sha256() == now.sha256() != before.sha256()


def test_a_stopped_approval_grows_no_tuned_children():
    w, r = _good_mix()
    spec, digest = em._spec(), em._digest()

    def kinds(policy):
        returns = em._returns(spec.spec_id, "candidate", (w * r).sum(axis=1), spec=spec,
                               turnover=em.traded(w))
        return {p.mutation for p in explore(
            asof=date(2026, 12, 23), specs=[spec], digests={digest.paper.key: digest},
            paper_texts={digest.paper.key: em.PAPER_TEXT}, run_backtest=lambda s: returns,
            baseline=em._returns("b1", "baseline", np.zeros(N), turnover=0.0),
            policy=policy, now=em.NOW, skill_policy=FAST,
            skill_panels={spec.spec_id: _panel(w, r, WHOLE, spec=spec)}).proposals}
    assert "robustness" in kinds(BEFORE) and not kinds(POLICY)


@pytest.mark.parametrize(("policy", "decision"), [
    (POLICY, "keep_watching"), (ALLOWED, "candidate_for_approval"),
    (BEFORE, "candidate_for_approval")])
def test_one_setting_says_what_a_check_that_was_not_run_does(policy, decision):
    w, r = _world(edge=0.03)
    v = _verdict(w, r, panels=False, policy=policy)
    codes = tuple(f"SKILL_CHECK_NOT_RUN:{n}" for n in ("no_change", "shuffled", "simplest"))
    assert v.decision == decision and v.skill_checks.missing == ("no_change", "shuffled", "simplest")
    assert v.requires_human_approval == (decision == "candidate_for_approval")
    if policy is BEFORE:
        assert not set(codes) & set(v.reason_codes)
    else:  # first when it stopped the approval, last when it was let through
        assert (v.reason_codes[:3] if decision == "keep_watching" else v.reason_codes[-3:]) == codes


def test_the_checks_never_touch_a_verdict_that_is_not_an_approval():
    w, r = _world(seed=1)
    before, now = (_verdict(w, r, policy=p) for p in (BEFORE, POLICY))
    assert before.decision != "candidate_for_approval" and now.skill_checks.missing
    assert (now.decision, now.reason_codes, now.headline) \
        == (before.decision, before.reason_codes, before.headline)


def test_earlier_policies_stay_available_and_keep_their_identity():
    w, r = _world(edge=0.03)
    v = _verdict(w, r, policy=ExplorationPolicy(
        version="exploration/1", n_boot=499, fate=FatePolicy(version="paper-fate/2", n_boot=499)))
    assert v.skill_checks is None and v.model_exposure is None
    # Both dumps as main wrote them before paper-fate/3 existed; run digests hash them.
    two = ExplorationPolicy(version="exploration/2")
    assert two.fate == FatePolicy(version="paper-fate/2")
    assert json.dumps(two.model_dump(mode="json"), sort_keys=True) == (
        '{"alpha": 0.05, "blend_weight": 0.1, "bucket_block_days": 5, "fate": {"alpha": 0.05, '
        '"block_days": 21, "cost_stress_multiplier": 2.0, "dsr_min": 0.95, "integrate_weight": '
        '0.1, "max_corr_independent": 0.5, "max_drawdown_worsening": 0.02, "min_holdout_days": '
        '252, "n_boot": 2000, "overlay_growth_margin": 0.005, "seed": 0, "version": '
        '"paper-fate/2"}, "max_corr_complement": 0.5, "max_drawdown_worsening": 0.02, '
        '"min_bucket_days": 63, "n_boot": 2000, "redundant_corr": 0.8, "seed": 0, '
        '"tail_quantile": 0.1, "version": "exploration/2"}')


@pytest.mark.parametrize(("version", "fate"), [
    ("exploration/3", "paper-fate/2"), ("exploration/2", "paper-fate/3")])
def test_the_checks_decide_in_both_rules_or_in_neither(version, fate):
    with pytest.raises(ValueError, match="does not go with"):
        ExplorationPolicy(version=version, fate=FatePolicy(version=fate))


def test_a_panel_from_another_spec_is_refused():
    w, r = _world()
    spec = em._spec()
    with pytest.raises(ValueError, match="built from another spec"):
        explore(asof=date(2026, 12, 23), specs=[spec], digests={}, paper_texts={},
                run_backtest=lambda s: None, baseline=em._returns("b1", "baseline", np.zeros(N)),
                skill_panels={spec.spec_id: _panel(w, r)})


def _llm(cutoff):
    return PretrainedModel(name="some-llm", version="v7", used_for="signal",
                           training_cutoff=cutoff, dates_from="made up for this test")


@pytest.mark.parametrize(("models", "kind", "decision", "code", "status"), [
    (None, "rule", "candidate_for_approval", None, "not_stated"),
    ((), "rule", "candidate_for_approval", None, "no_model"),
    ((_llm("2020-12"),), "llm", "candidate_for_approval", None, "clean"),
    ((_llm("2021-12"),), "llm", "insufficient_evidence", "MODEL_TRAINED_ON_EVIDENCE_PERIOD",
     "partly_clean"),
    ((_llm(None),), "rule", "insufficient_evidence", "MODEL_CUTOFF_UNKNOWN", "cutoff_unknown"),
    (None, "llm", "insufficient_evidence", "MODEL_CUTOFF_UNKNOWN", "cutoff_unknown"),
])
def test_evidence_a_model_was_trained_on_does_not_count(models, kind, decision, code, status):
    w, r = _world(edge=0.03)
    v = _verdict(w, r, spec=em._spec(models=models, method_kind=kind), simplest=WHOLE)
    assert v.decision == decision, v.reason_codes
    assert v.model_exposure.status == status
    assert (v.reason_codes[0] == code) if code else ("MODEL" not in " ".join(v.reason_codes))
    assert not v.live_effect


def test_specs_digests_and_children_from_before_the_model_fields_keep_their_identity():
    # Computed on main before the fields existed.
    spec = em._spec()
    assert spec.sha256() == (
        "88c5982d6b97421975b51d8657650d48ef6de4645e44924460afe90e1c1341a0")
    assert em._digest().sha256() == (
        "107c9f5f5065d064453447ffdf17b4419bc00e9d42fea051a9f0b4b87c2b388a")
    assert em._spec(models=()).sha256() != spec.sha256()
    cand, base, p1, p2 = em._world(calm=0.002, stress=-0.0025)
    report, _ = em._run(cand, base, p1, p2, library=[em._other_digest()])
    assert [p.child.spec_id for p in report.proposals] == [
        "news-tone-ls.gate-abd0a98bb7",
        "news-tone-ls.recombine-66d1b9f5eb",
    ]
