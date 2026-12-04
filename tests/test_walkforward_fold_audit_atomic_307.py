"""#307: record every scheduled OOS fold, including skips and failed attempts."""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import pytest

import reflexive.research.hidden.walkforward as wf
from test_frozen_walkforward_routing_atomic_290 import _inject, _prices
from test_walkforward_density_integrity_atomic_298 import _wire_scoring_path


def score(n=350, *, audit=None, step=63, min_events=8, close=None):
    prices = _prices(n) if close is None else close
    return wf.walk_forward_event_score(
        prices, "GLD", horizon=5, step=step, n_factors=1,
        min_events=min_events, min_assets=3, factor_basis="train_frozen",
        fold_audit=audit)


def test_no_eligible_event_is_a_reason_coded_scheduled_fold(monkeypatch):
    _inject(monkeypatch)
    audit = []
    result = score(audit=audit)
    assert result.empty
    assert [v["status"] for v in audit] == [
        "insufficient_history", "insufficient_mature_events"]
    expected = {"decision_date": _prices().index[320].isoformat(),
                      "factor_basis": "train_frozen", "status": "insufficient_mature_events",
                      "eligible_events": 0, "conditional_samples": 0, "baseline_samples": 0,
                      "original_source_first_known_attested": False,
                      "promotion_authorized": False, "broker_execution_allowed": False}
    assert {key: audit[-1][key] for key in expected} == expected
    assert len(audit[-1]["fold_training_sha256"]) == 64
    assert audit[-1]["fold_train_end"] == _prices().index[315].isoformat()
    assert audit[-1]["fold_heldout_start"] == _prices().index[316].isoformat()
    assert audit[-1]["fold_heldout_end"] == _prices().index[320].isoformat()
    assert audit[-1]["fold_model_assets"] == ["GLD", "VOO", "TLT"]
    assert audit[-1]["fold_factor_columns"] == ["LF1"]
    assert audit[-1]["fold_basis_comparable_across_folds"] is False
    assert "fold_training_sha256" not in audit[0]  # warm-up has no fitted basis
    assert json.loads(json.dumps(audit)) == audit


def test_warmup_folds_are_not_silently_dropped(monkeypatch):
    _inject(monkeypatch)
    audit = []
    result = score(step=35, audit=audit)
    assert result.empty
    assert [record["status"] for record in audit] == [
        "insufficient_history", "insufficient_history", "insufficient_mature_events"
    ]
    assert [record["decision_date"] for record in audit] == [
        _prices().index[i].isoformat() for i in [257, 292, 327]
    ]


def test_two_folds_scored_return_matching_dated_ledger(monkeypatch):
    _wire_scoring_path(monkeypatch)

    class Density:
        def __call__(self, value):
            return np.array([0.25])

    monkeypatch.setattr(wf, "gaussian_kde", lambda *a, **k: Density())
    audit = []
    prices = _prices(410)
    original = prices.copy(deep=True)
    result = score(audit=audit, close=prices)
    assert len(result) == 2
    assert len(audit) == 3  # one scheduled but insufficient-history warmup
    assert audit[0]["status"] == "insufficient_history"
    scored = audit[1:]
    assert [v["status"] for v in scored] == ["scored", "scored"]
    assert [v["decision_date"] for v in scored] == [t.isoformat() for t in result["date"]]
    assert all(v["eligible_events"] == 90 for v in scored)
    assert all(v["conditional_samples"] >= 30 for v in scored)
    assert all(v["baseline_samples"] >= 100 for v in scored)
    assert all(not v["promotion_authorized"] and not v["broker_execution_allowed"]
               and not v["original_source_first_known_attested"] for v in audit)
    pd.testing.assert_frame_equal(prices, original)


def test_insufficient_weighted_density_support_records_reason(monkeypatch):
    _inject(monkeypatch)
    dates = _prices().index
    events_mod = sys.modules["reflexive.research.hidden.events"]
    synthetic_mod = sys.modules["reflexive.research.hidden.synthetic"]
    from types import SimpleNamespace
    event = SimpleNamespace(date=dates[120], event_id="ONE", complete=True)
    events_mod.make_events = lambda *args: [event]
    events_mod.complete_response = lambda *args, **kwargs: True
    synthetic_mod.synthetic_event = lambda *a, **k: {
        "contributors": pd.DataFrame({"event_id": ["ONE"], "weight": [1.]})
    }
    audit = []
    assert score(audit=audit, min_events=1).empty
    assert audit[-1]["status"] == "insufficient_density_support"
    assert audit[-1]["eligible_events"] == 1
    assert audit[-1]["conditional_samples"] < 30
    assert audit[-1]["baseline_samples"] >= 100


def test_attempted_synthetic_failure_is_captured_before_raise(monkeypatch):
    _wire_scoring_path(monkeypatch)
    synthetic_mod = sys.modules["reflexive.research.hidden.synthetic"]
    def unavailable(*a, **k):
        raise ValueError("nonidentifiable factor basis")
    synthetic_mod.synthetic_event = unavailable
    audit = []
    with pytest.raises(ValueError, match="synthetic analog unavailable"):
        score(audit=audit)
    assert [v["status"] for v in audit] == [
        "insufficient_history", "synthetic_analog_inconclusive"]
    assert audit[-1]["eligible_events"] == 90


def test_kde_singular_fit_records_failed_attempt(monkeypatch):
    _wire_scoring_path(monkeypatch)
    prices = _prices()
    prices["GLD"] = 100.0  # genuine SciPy singular covariance
    audit = []
    with pytest.raises(ValueError, match="kernel fit unavailable"):
        score(audit=audit, close=prices)
    assert audit[-1]["status"] == "kde_fit_inconclusive"
    assert audit[-1]["conditional_samples"] >= 30
    assert audit[-1]["baseline_samples"] >= 100


def test_negative_density_records_attempted_fold_not_scored(monkeypatch):
    _wire_scoring_path(monkeypatch)
    class Negative:
        def __call__(self, value):
            return np.array([-0.5])
    monkeypatch.setattr(wf, "gaussian_kde", lambda *a, **k: Negative())
    audit = []
    with pytest.raises(ValueError, match="finite nonnegative kernel densities"):
        score(audit=audit)
    assert audit[-1]["status"] == "kde_density_inconclusive"


def test_unexpected_error_retains_unresolved_scheduled_fold(monkeypatch):
    _wire_scoring_path(monkeypatch)
    synthetic_mod = sys.modules["reflexive.research.hidden.synthetic"]
    def bug(*args, **kwargs):
        raise RuntimeError("unexpected internal bug")
    synthetic_mod.synthetic_event = bug
    audit = []
    with pytest.raises(RuntimeError, match="unexpected internal bug"):
        score(audit=audit)
    assert [v["status"] for v in audit] == [
        "insufficient_history", "scheduled_unresolved"]


@pytest.mark.parametrize("wrong", [{}, (), [dict(status="old")], "", None])
def test_audit_sink_is_exactly_new_empty_list_or_disabled(monkeypatch, wrong):
    _inject(monkeypatch)
    if wrong is None:
        assert score(audit=None).empty
    else:
        with pytest.raises(ValueError, match="new empty list"):
            score(audit=wrong)


def test_no_audit_requested_keeps_existing_data_frame_contract(monkeypatch):
    _inject(monkeypatch)
    out = score()
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == ["date", "ll_cond", "ll_uncond", "ll_gain", "n_events", "ess"]
