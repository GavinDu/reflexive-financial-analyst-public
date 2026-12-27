"""The pass rules in the Rust core give what the Python versions gave, for every input
that can tell them apart: each number just under, at and just over its bar."""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import pytest
import python_reference as reference

from reflexive.exploration import verdict
from reflexive.research.papers.fates import Assessment, Fate, FatePolicy, decide

NOW = "2026-12-26T00:00:00+00:00"
P = (0.04, 0.05, 0.06)  # around alpha


def assessment(version, *, hard=(), overlay=None, book="real", **values):
    metrics = {"deflated_sharpe": {"dsr": values.get("dsr", 0.99)},
               "net_sharpe_annualized": values.get("sharpe", 1.0)}
    if overlay is not None:
        metrics["overlay"] = overlay
    return Assessment(
        candidate_id="C", paper_key="p", evidence_sha256="0" * 64, n_days=300,
        hard_fail=hard, metrics=metrics, p_standalone=0.01, p_incremental=0.01,
        corr_with_main=values.get("corr", 0.1), drawdown_worsening=values.get("worse", 0.0),
        policy_version=version, p_overlay=None if overlay is None else 0.01,
        main_is_synthetic=book == "synthetic", main_is_absent=book == "absent")


def same(a, version, **p):
    args = {"policy": FatePolicy(version=version), "now": NOW,
            "p_standalone_adj": 0.01, "p_incremental_adj": 0.01} | p
    got = decide(a, **args)
    assert got == reference.decide(a, **args)
    return got


@pytest.mark.parametrize("version", ["paper-fate/1", "paper-fate/3", "paper-fate/6"])
def test_fate_of_a_return_strategy(version):
    seen = set()
    for hard, dsr, sharpe, p1, p2, worse, corr, book in itertools.product(
            ((), ("COST_FRAGILE", "LOOKAHEAD_DETECTED")), (None, 0.94, 0.95), (None, -0.1, 0.0),
            P, P, (None, 0.02, 0.021), (None, -0.5, 0.51), ("real", "synthetic", "absent")):
        a = assessment(version, hard=hard, dsr=dsr, sharpe=sharpe, worse=worse, corr=corr,
                       book=book)
        rec = same(a, version, p_standalone_adj=p1, p_incremental_adj=p2)
        seen |= {rec.fate, *rec.reason_codes}
    assert set(Fate) <= seen
    assert {"IMPROVES_MAIN_FLOW", "STANDALONE_EDGE_LOW_CORRELATION", "REDUNDANT_WITH_MAIN",
            "BAD_PERFORMANCE", "NO_USABLE_EDGE", "SYNTHETIC_MAIN_BOOK"} <= seen
    assert ("NO_MAIN_BOOK" in seen) == (version == "paper-fate/6")


def test_fate_of_a_risk_overlay():
    seen = set()
    for hard, p, risk, growth, gain, book in itertools.product(
            ((), ("COST_FRAGILE",)), P, P, P, (None, -0.01, 0.0),
            ("real", "synthetic", "absent")):
        overlay = {"downside_test": {"p_value": risk}, "drawdown_gain_matched": gain,
                   "growth_noninferiority_test": {"p_value": growth}}
        rec = same(assessment("paper-fate/6", hard=hard, overlay=overlay, book=book),
                   "paper-fate/6", p_overlay_adj=p)
        seen |= {rec.fate, *rec.reason_codes}
    assert {Fate.INTEGRATE, Fate.DISCARD, "NOT_SIGNIFICANT_AFTER_HOLM",
            "OVERLAY_DRAWDOWN_DEEPER_AT_MATCHED_VOL"} <= seen
    empty = assessment("paper-fate/6", overlay={})  # tests that did not run
    assert same(empty, "paper-fate/6", p_overlay_adj=1.0).fate == Fate.DISCARD
    with pytest.raises(ValueError, match="family-adjusted overlay"):
        decide(empty, p_standalone_adj=1.0, p_incremental_adj=1.0)


def test_decision_of_an_exploration():
    codes = ["LOOKAHEAD_DETECTED", "MODEL_CUTOFF_UNKNOWN", "NEWS_SCORED_AFTER_THE_FACT",
             "INSUFFICIENT_HOLDOUT", "REPLICATION_FAILED", "COST_FRAGILE"]
    seen = set()
    for chosen in itertools.product((False, True), repeat=len(codes)):
        reasons = [code for code, on in zip(codes, chosen, strict=True) if on]
        for fate, grade, unclean, supports, gains in itertools.product(
                Fate, ("synthetic", "replication", "post_publication_oos"),
                (None, "MODEL_CUTOFF_UNKNOWN", "MODEL_SAW_THE_TEST_DAYS"),
                (False, True), (False, True)):
            args = (
                SimpleNamespace(fate=fate, reason_codes=(*reasons, "NO_USABLE_EDGE")), grade,
                [SimpleNamespace(status="supports" if supports else "neutral")],
                [SimpleNamespace(relation="complement" if gains else "similar")],
                ["NO_USABLE_EDGE"],
                None if unclean is None else SimpleNamespace(reason_code=unclean))
            got = verdict._decide(*args)
            assert got == reference.explore_decision(*args)
            seen.add(got[0])
    assert len(seen) == 5


@pytest.mark.parametrize("code", sorted(reference._HARD_REJECT))
def test_each_hard_reason_rejects_whatever_else_speaks_for_it(code):
    fate = SimpleNamespace(fate=Fate.INTEGRATE, reason_codes=(code,))
    assert verdict._decide(fate, "post_publication_oos", [], [], []) == ("reject", [code])
