"""#309: source-bound OOS fold ledger + local deterministic replay receipts."""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest
from test_frozen_walkforward_routing_atomic_290 import _inject, _prices
from test_local_replay_manifest_atomic_18 import spec as legacy_spec
from test_walkforward_density_integrity_atomic_298 import _wire_scoring_path

import reflexive.research.hidden.walkforward as wf
from reflexive.research.hidden.walkforward_replay import evaluate_hidden_oos_replay
from reflexive.research.local_replay import (
    ReplayError,
    create_local_manifest,
    replay_local_manifest,
)


def csv_source(prices):
    headers = ["timestamp"] + list(prices.columns)
    lines = [",".join(headers)]
    for dt, row in prices.iterrows():
        lines.append(",".join([dt.isoformat()] + [repr(float(value)) for value in row]))
    return ("\n".join(lines) + "\n").encode("utf-8")


def bound_spec(prices):
    spec = legacy_spec()
    spec["config"] = {
        "target": "GLD", "horizon": 5, "step": 63, "n_factors": 1,
        "min_events": 8, "min_assets": 3, "factor_basis": "train_frozen",
    }
    spec["source_revision_ids"] = {"prices": "fixture-source-identity-unverified"}
    spec["train_test_split"] = {
        "train_end": prices.index[319].isoformat(),
        "test_start": prices.index[320].isoformat(),
        "test_end": prices.index[-1].isoformat(),
    }
    spec["decision_asof"] = prices.index[-1].isoformat()
    return spec


def create(tmp_path, prices, spec=None):
    (tmp_path / "prices.csv").write_bytes(csv_source(prices))
    return create_local_manifest(
        tmp_path, bound_spec(prices) if spec is None else spec,
        {"prices": "prices.csv"}, evaluate_hidden_oos_replay)


def test_unscored_cohort_receipt_records_all_scheduled_and_replays(monkeypatch, tmp_path):
    _inject(monkeypatch)
    prices = _prices()
    path = create(tmp_path, prices)
    outcome = replay_local_manifest(tmp_path, path, evaluate_hidden_oos_replay)
    assert outcome["reproduced"] is True
    assert outcome["report"]["performance_verdict"] == "INCONCLUSIVE"
    assert outcome["report"]["n_scheduled"] == 2
    assert outcome["report"]["n_scored_published"] == 0
    assert outcome["report"]["result_reason"] == "NO_OOS_SCORES"
    assert [x["status"] for x in outcome["evidence"]["fold_audit"]] == [
        "insufficient_history", "insufficient_mature_events"]
    assert outcome["evidence"]["source_observed_rows"] == len(prices)
    assert not outcome["broker_execution_allowed"]
    assert not outcome["source_first_known_attested"]
    assert json.loads(json.dumps(outcome["evidence"])) == outcome["evidence"]
    assert create(tmp_path, prices) == path


def test_scored_cohort_receipt_replays_full_scores_and_fold_coverage(monkeypatch, tmp_path):
    _wire_scoring_path(monkeypatch)

    class Density:
        def __call__(self, value):
            return np.array([0.25])

    monkeypatch.setattr(wf, "gaussian_kde", lambda *a, **k: Density())
    prices = _prices(410)
    path = create(tmp_path, prices)
    output = replay_local_manifest(tmp_path, path, evaluate_hidden_oos_replay)
    assert output["report"]["result_reason"] == "UNVERIFIED_SOURCE"
    assert output["report"]["n_scheduled"] == 3
    assert output["report"]["n_scored_published"] == 2
    assert output["report"]["n_scored_attempted"] == 2
    evidence = output["evidence"]
    assert [x["status"] for x in evidence["fold_audit"]] == [
        "insufficient_history", "scored", "scored"]
    assert [x["decision_date"] for x in evidence["scored_rows"]] == [
        x["decision_date"] for x in evidence["fold_audit"] if x["status"] == "scored"]
    assert all(row["ess"] > row["eligible_events"] for row in evidence["scored_rows"])
    assert all(not output["report"][name] for name in (
        "original_source_first_known_attested", "broker_execution_allowed", "promotion_authorized"))


def test_replayed_density_output_change_is_detected_by_source_receipt(monkeypatch, tmp_path):
    _wire_scoring_path(monkeypatch)

    class Density:
        def __init__(self, value):
            self.value = value
        def __call__(self, value):
            return np.array([self.value])

    calls = []
    def first(*args, **kwargs):
        calls.append(1)
        return Density(.5 if len(calls) % 2 else .25)
    monkeypatch.setattr(wf, "gaussian_kde", first)
    path = create(tmp_path, _prices(410))
    def different(*args, **kwargs):
        return Density(.25)
    monkeypatch.setattr(wf, "gaussian_kde", different)
    with pytest.raises(ReplayError, match="REPORT_MISMATCH|EVIDENCE_MISMATCH"):
        replay_local_manifest(tmp_path, path, evaluate_hidden_oos_replay)


def test_local_price_revision_breaks_replay_and_changes_receipt(monkeypatch, tmp_path):
    _inject(monkeypatch)
    prices = _prices()
    old = create(tmp_path, prices)
    revised = prices.copy()
    revised.iloc[50, 0] *= 1.05
    newer = create(tmp_path, revised)
    assert old != newer
    with pytest.raises(ReplayError, match="CORRUPT_ARTIFACT"):
        replay_local_manifest(tmp_path, old, evaluate_hidden_oos_replay)
    assert replay_local_manifest(tmp_path, newer, evaluate_hidden_oos_replay)["reproduced"]


def test_known_analog_failure_is_persisted_as_explicit_inconclusive(monkeypatch, tmp_path):
    _wire_scoring_path(monkeypatch)
    syn = sys.modules["reflexive.research.hidden.synthetic"]
    def unavailable(*args, **kwargs):
        raise ValueError("no comparable events")
    syn.synthetic_event = unavailable
    path = create(tmp_path, _prices())
    result = replay_local_manifest(tmp_path, path, evaluate_hidden_oos_replay)
    assert result["report"]["result_reason"] == "ANALOG_INCONCLUSIVE"
    assert result["report"]["n_scored_published"] == 0
    assert result["report"]["n_scored_attempted"] == 0
    assert result["evidence"]["fold_audit"][-1]["status"] == "synthetic_analog_inconclusive"


def test_late_failed_fold_preserves_prior_scored_attempt_but_publishes_none(monkeypatch, tmp_path):
    _wire_scoring_path(monkeypatch)
    syn = sys.modules["reflexive.research.hidden.synthetic"]
    original = syn.synthetic_event
    count = []
    def sometimes_unavailable(*args, **kwargs):
        count.append(1)
        if len(count) > 1:
            raise ValueError("no comparable events on later date")
        return original(*args, **kwargs)
    syn.synthetic_event = sometimes_unavailable
    class Density:
        def __call__(self, value):
            return np.array([0.25])
    monkeypatch.setattr(wf, "gaussian_kde", lambda *a, **k: Density())
    path = create(tmp_path, _prices(410))
    # Reset stateful test spy: a real source replay is deterministic when the
    # trusted evaluator and its model state are reset to their recorded seed.
    count.clear()
    output = replay_local_manifest(tmp_path, path, evaluate_hidden_oos_replay)
    assert output["report"]["result_reason"] == "ANALOG_INCONCLUSIVE"
    assert output["report"]["n_scored_attempted"] == 1
    assert output["report"]["n_scored_published"] == 0
    assert [x["status"] for x in output["evidence"]["fold_audit"]] == [
        "insufficient_history", "scored", "synthetic_analog_inconclusive"]
    assert output["evidence"]["scored_rows"] == []


def test_error_text_alone_cannot_forge_a_known_model_failure(monkeypatch, tmp_path):
    import reflexive.research.hidden.walkforward_replay as replay_module
    _inject(monkeypatch)
    def forged(*args, **kwargs):
        raise ValueError("hidden walk-forward synthetic analog unavailable; OOS cohort inconclusive")
    monkeypatch.setattr(replay_module, "walk_forward_event_score", forged)
    with pytest.raises(ValueError, match="synthetic analog unavailable"):
        create(tmp_path, _prices())
    assert not (tmp_path / "manifests").exists()


def test_unexpected_software_error_fails_without_receipt(monkeypatch, tmp_path):
    _wire_scoring_path(monkeypatch)
    syn = sys.modules["reflexive.research.hidden.synthetic"]
    def bug(*args, **kwargs):
        raise RuntimeError("unexpected scoring integration error")
    syn.synthetic_event = bug
    with pytest.raises(RuntimeError, match="unexpected scoring integration error"):
        create(tmp_path, _prices())
    assert not (tmp_path / "manifests").exists()


@pytest.mark.parametrize("what", ["naive_date", "bad_mark", "duplicate_date", "missing_column", "unknown_basis", "wrong_revision_role", "overlap", "later_source"])
def test_replay_input_contract_fails_closed_before_manifest(monkeypatch, tmp_path, what):
    _inject(monkeypatch)
    p = _prices()
    cfg = bound_spec(p)
    data = csv_source(p)
    if what == "naive_date":
        data = data.replace(p.index[0].isoformat().encode(), p.index[0].strftime('%Y-%m-%d').encode(), 1)
    elif what == "bad_mark":
        data = data.replace(b",", b",NaN,", 1)
    elif what == "duplicate_date":
        data = data.replace(p.index[1].isoformat().encode(), p.index[0].isoformat().encode(), 1)
    elif what == "missing_column":
        data = data.replace(b"timestamp,GLD,VOO,TLT", b"timestamp,GLD,VOO")
    elif what == "unknown_basis":
        cfg["config"]["factor_basis"] = "retrospective"
    elif what == "wrong_revision_role":
        cfg["source_revision_ids"] = {"news": "unrelated"}
    elif what == "overlap":
        cfg["train_test_split"]["test_start"] = p.index[319].isoformat()
    else:
        cfg["decision_asof"] = p.index[-2].isoformat()
    (tmp_path / "prices.csv").write_bytes(data)
    with pytest.raises((ValueError, ReplayError)):
        create_local_manifest(tmp_path, cfg, {"prices": "prices.csv"}, evaluate_hidden_oos_replay)
    assert not (tmp_path / "manifests").exists()
