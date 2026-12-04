"""Tests for the Bayesian mispricing layer and its fusion with cases."""
import numpy as np
import pandas as pd

from reflexive.bayes.mispricing import (bayesian_update, extract_implied_prior,
                             mispricing_report, repricing_probability)
from reflexive.bayes.cases import (approved_edges, approve_edge_case,
                             open_cases_for_report, open_mispricing_case)
from reflexive.bayes.investigate import graph as graph_mod
from reflexive.bayes.investigate.rules import errors, validate_case
from reflexive.bayes.investigate.store import Store
from reflexive.core.state import build_state_from_frames, make_synthetic_bars
from data_loader.market import make_synthetic_paxg
from reflexive.core.state import attach_offhours


def _state():
    syn = make_synthetic_bars(["SPY", "TLT", "GLD", "UUP", "HYG", "BZ=F"])
    st = build_state_from_frames(syn["close"], syn["volume"], syn["ohlc"],
                                 syn["macro"])
    return attach_offhours(st, make_synthetic_paxg(syn["close"]["GLD"]))


def test_conjugate_update_math():
    # prior N(0, 1), likelihood N(1, 0.25) -> posterior N(0.8, 0.2)
    m, v = bayesian_update(0.0, 1.0, 1.0, 0.25)
    assert abs(m - 0.8) < 1e-9
    assert abs(v - 0.2) < 1e-9
    # weak evidence barely moves the prior
    m2, _ = bayesian_update(0.0, 1.0, 5.0, 100.0)
    assert abs(m2) < 0.1


def test_mispricing_report_runs():
    st = _state()
    rep = mispricing_report(st)
    assert not rep.empty
    for col in ("assumption", "implied", "posterior", "edge_z",
                "repricing_p", "bet_score", "evidence_notes"):
        assert col in rep.columns
    assert rep["edge_z"].notna().all()
    assert ((rep["repricing_p"] >= 0) & (rep["repricing_p"] <= 1)).all()
    priors = extract_implied_prior(st)
    assert set(rep["assumption"]) == set(priors)


def test_edge_opens_validated_case():
    st = _state()
    rep = mispricing_report(st)
    store = Store(":memory:")
    cids = open_cases_for_report(store, rep, min_abs_edge_z=0.0)
    assert cids, "expected at least one case"
    cid = cids[0]
    # case is rule-valid and has competing hypotheses
    assert errors(validate_case(store, cid)) == []
    cards = graph_mod.compare_hypotheses(store, cid)
    assert len(cards) == 2
    # human gate: approving HYP-A marks only that node
    approve_edge_case(store, cid, reviewer="pm-test", note="looks right")
    assert store.get_node(f"{cid}-A").approved is True
    assert store.get_node(f"{cid}-B").approved is False
    assert approved_edges(store, cids) == [
        {"case_id": cid, "title": store.get_case(cid).title}]
    # trace reaches the evidence behind the edge
    res = graph_mod.trace_backward(store, cid, f"{cid}-A")
    assert res["n_paths"] >= 1
    store.close()


def test_repricing_probability_bounded():
    st = _state()
    rp = repricing_probability(st)
    assert 0.0 <= rp <= 1.0
