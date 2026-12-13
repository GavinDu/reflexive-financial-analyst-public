"""P0 evidence quality, immutable manifests and audit regressions."""
from __future__ import annotations

import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from reflexive.research.probability_calibration import (
    brier_decomposition,
    chronological_calibration,
    rolling_origin_calibration,
)
from reflexive.research.provenance import (
    AuditLog,
    build_manifest,
    verify_manifest,
    write_manifest,
)
from rfa.calibration import apply as calibration_adapter
from rfa.manifest import apply as manifest_adapter


def _forecasts(n=250, seed=42, leaked=False):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")
    score = rng.standard_normal(n) * 1.8
    truth = (rng.random(n) < (1 / (1 + np.exp(-score)))).astype(int)
    return [{
        "issued_at": t.isoformat(),
        "label_available_at": (t + pd.Timedelta(
            days=500 if leaked else 1)).isoformat(),
        "score": float(z), "outcome": int(y),
        "regime": "stable" if i % 2 else "volatile",
        "case_id": f"independent-fixture-event-{i}",
    } for i, (t, z, y) in enumerate(zip(days, score, truth))]


def test_murphy_identity_and_brier_are_exact_for_repeated_probabilities():
    p = [0.25, 0.25, 0.75, 0.75, 0.75]
    y = [0, 1, 1, 1, 0]
    metrics = brier_decomposition(p, y)
    assert metrics["brier"] == pytest.approx(
        metrics["reliability"] - metrics["resolution"]
        + metrics["uncertainty"])
    assert metrics["murphy_residual"] == pytest.approx(0, abs=1e-12)


def test_chronological_calibration_requires_past_labels_and_holdout_skill():
    good = chronological_calibration(_forecasts())
    assert good["n_time_eligible_train"] >= 100
    assert good["n_holdout"] >= 50
    assert good["calibration_eligible"]
    assert good["holdout_brier_skill"] > 0
    assert good["promotion_authorized"] is False
    assert good["broker_execution_allowed"] is False
    late = chronological_calibration(_forecasts(leaked=True))
    assert late["status"] == "insufficient_evidence"
    assert "too_few_time_eligible_training_labels" in late["reason_codes"]


def test_calibration_rejects_nonbinary_results_and_duplicate_times():
    rows = _forecasts()
    bad = list(rows)
    bad[0] = dict(bad[0], outcome=0.25)
    with pytest.raises(ValueError, match="binary"):
        chronological_calibration(bad)
    bad = list(rows)
    bad[1] = dict(bad[1], issued_at=bad[0]["issued_at"])
    with pytest.raises(ValueError, match="duplicate"):
        chronological_calibration(bad)


def test_calibration_adaptor_is_research_only(tmp_path):
    p = tmp_path / "forecast.json"
    p.write_text(json.dumps(_forecasts()))
    result = calibration_adapter({"schema": "rfa/1"}, forecasts=p)
    assert result["calibration"]["results"]["calibration_eligible"]
    assert not result["calibration"]["broker_execution_allowed"]


def test_manifest_is_content_addressed_and_detects_source_mutation(tmp_path):
    file = tmp_path / "prices.csv"
    file.write_text("date,SPY\n2026-11-10,100\n")
    kwargs = {"decision_asof": "2026-11-11T15:00:00+00:00",
                  "files": {"market": file}, "config": {"cost_bps": 5},
                  "source_version": {"commit": "synthetic-fixture"}}
    m = build_manifest(**kwargs)
    assert m == build_manifest(**kwargs)
    location = write_manifest(m, tmp_path / "artifacts")
    assert location.exists()
    verify_manifest(json.loads(location.read_text()))
    file.write_text("date,SPY\n2026-11-10,120\n")
    with pytest.raises(ValueError, match="source file changed"):
        verify_manifest(m)


def test_audit_chain_rejects_direct_updates_and_missing_events(tmp_path):
    audit = AuditLog(tmp_path / "audit.sqlite3")
    a = audit.append("decision", {"status": "research_only"},
                     "2026-11-11T14:00:00+00:00")
    b = audit.append("gate", {"act": False},
                     "2026-11-11T14:01:00+00:00")
    assert a != b
    assert audit.verify()["n_events"] == 2
    with pytest.raises(sqlite3.IntegrityError):
        audit.conn.execute("UPDATE audit_events SET payload='tamper'")
    audit.close()


def test_manifest_adapter_records_source_hash_and_non_broker_audit(tmp_path):
    src = tmp_path / "snapshot.csv"
    src.write_text("x\n1\n")
    doc = {"schema": "rfa/1", "asof": "2026-11-11T18:00:00+00:00",
           "gate": {"act": False, "reason_codes": ["insufficient_proof"]}}
    out = manifest_adapter(
        doc, files={"snapshot": src},
        manifest_dir=tmp_path / "manifests", audit_db=tmp_path / "audit.sqlite3")
    assert out["run_manifest"]["audit_status"]["verified"]
    assert out["run_manifest"]["broker_execution_allowed"] is False
    assert out["run_manifest"]["manifest_sha256"]
    assert not out.get("broker_execution_allowed", False)


def test_calibration_refuses_outcomes_after_declared_asof(tmp_path):
    path = tmp_path / "forecasts.json"
    path.write_text(json.dumps(_forecasts()))
    with pytest.raises(ValueError, match="future"):
        calibration_adapter(
            {"schema": "rfa/1", "asof": "2024-04-01T16:00:00+00:00"},
            forecasts=path)


def test_rolling_calibration_uses_past_labels_only_and_paired_folds(tmp_path):
    records = _forecasts(n=420, seed=7)
    result = rolling_origin_calibration(
        records, min_train=80, test_size=20,
        min_folds=8, min_regime_n=40, n_boot=200)
    assert result["n_valid_folds"] >= 8
    assert result["n_holdout_predictions"] >= 160
    assert result["holdout_brier_skill"] > 0
    assert result["paired_block_bootstrap"]["n_folds"] == result["n_valid_folds"]
    assert result["promotion_authorized"] is False
    assert result["broker_execution_allowed"] is False
    file = tmp_path / "historical_forecasts.json"
    file.write_text(json.dumps(records))
    out = calibration_adapter(
        {"schema": "rfa/1"}, forecasts=file,
        rolling=True, test_size=20, min_train=80, min_test=40)
    assert out["calibration"]["results"]["method"] == "regularized_platt_rolling_origin"
    assert out["calibration"]["broker_execution_allowed"] is False


def test_rolling_calibration_rejects_labels_unavailable_at_forecast_date():
    report = rolling_origin_calibration(
        _forecasts(n=250, leaked=True), min_train=80,
        test_size=20, n_boot=100)
    assert report["calibration_eligible"] is False
    assert report["status"] == "insufficient_evidence"
    assert report["n_valid_folds"] == 0


def test_audit_external_tip_detects_truncation_and_timestamp_reversal(tmp_path):
    audit = AuditLog(tmp_path / "anchored.sqlite3")
    first = audit.append("decision", {"state": "research_only"},
                         "2026-11-11T14:00:00Z")
    second = audit.append("gate", {"paper_risk_on": False},
                          "2026-11-11T14:01:00Z")
    assert audit.verify(expected_tip_sha256=second)["external_tip_checked"]
    with pytest.raises(ValueError, match="externally pinned tip"):
        audit.verify(expected_tip_sha256=first)
    with pytest.raises(ValueError, match="clock moved backward"):
        audit.append("attempted-backdate", {}, "2026-11-11T13:59:00Z")
    assert audit.verify(expected_tip_sha256=second)["n_events"] == 2
    audit.close()

    # Simulate privileged DB replacement; SQLite triggers do not survive
    # copying an older database image. The separately trusted pin catches it.
    other = AuditLog(tmp_path / "replaced.sqlite3")
    other.append("decision", {"state": "research_only"},
                 "2026-11-11T14:00:00Z")
    with pytest.raises(ValueError, match="externally pinned tip"):
        other.verify(expected_tip_sha256=second)
    other.close()


def _perfect_binary_forecasts(n: int = 260) -> list[dict]:
    """Synthetic separated binary scores: deliberately easy honest skill."""
    days = pd.bdate_range("2023-01-02", periods=n, tz="UTC")
    return [{
        "issued_at": t.isoformat(),
        "label_available_at": (t + pd.Timedelta(days=1)).isoformat(),
        "score": 3.0 if i % 2 else -3.0,
        "outcome": int(i % 2),
        "regime": "stable",
        "case_id": f"distinct-case-{i}",
    } for i, t in enumerate(days)]


def test_rolling_calibration_never_hides_failed_early_folds_behind_later_skill():
    rows = _perfect_binary_forecasts(260)
    # The first 45 labels are unavailable at each early training cutoff,
    # so several early folds must fail even if later folds look perfect.
    late = (pd.Timestamp(rows[-1]["issued_at"]) + pd.Timedelta(days=10)).isoformat()
    for record in rows[:45]:
        record["label_available_at"] = late
    report = rolling_origin_calibration(
        rows, min_train=40, test_size=10, min_folds=8,
        min_regime_n=1, n_boot=80)
    assert report["n_valid_folds"] >= 8
    assert report["n_skipped_folds"] > 0
    assert report["n_scheduled_folds"] == len(report["folds"])
    assert report["holdout_brier_skill"] > 0
    assert report["calibration_eligible"] is False
    assert report["status"] == "inconclusive_or_failed"
    assert "incomplete_chronological_fold_coverage" in report["reason_codes"]
    assert report["promotion_authorized"] is False


def test_rolling_calibration_unscored_final_outcome_is_not_silently_deleted():
    # 211 OOS samples after 40 train: 21 complete folds + 1 dropped event.
    report = rolling_origin_calibration(
        _perfect_binary_forecasts(251), min_train=40,
        test_size=10, min_folds=8, min_regime_n=1, n_boot=80)
    assert report["n_valid_folds"] >= 8
    assert report["n_skipped_folds"] == 0
    assert report["n_unscored_forecasts"] == 1
    assert report["holdout_brier_skill"] > 0
    assert report["calibration_eligible"] is False
    assert "incomplete_final_holdout_fold" in report["reason_codes"]


def test_differently_issued_forecasts_same_event_are_not_independent_trials():
    rows = _perfect_binary_forecasts(260)
    rows[31]["case_id"] = rows[30]["case_id"]
    with pytest.raises(ValueError, match="duplicate event case_id"):
        chronological_calibration(rows)
    with pytest.raises(ValueError, match="duplicate event case_id"):
        rolling_origin_calibration(rows)



def _insert_manual_hashed_audit_event(conn, *,
                                      seq: int, timestamp: str,
                                      previous: str, event_type: str,
                                      body: str) -> str:
    """Adversarial: consistent SHA and linkage but untrustworthy content."""
    from hashlib import sha256

    value = [seq, timestamp, event_type, body, previous]
    digest = sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    conn.execute(
        "INSERT INTO audit_events(sequence,recorded_at,event_type,"
        "payload,previous_sha256,event_sha256) VALUES(?,?,?,?,?,?)",
        (seq, timestamp, event_type, body, previous, digest))
    conn.commit()
    return digest


def test_audit_verification_rejects_hash_consistent_backward_clock(tmp_path):
    log = AuditLog(tmp_path / "chronological.db")
    first = log.append("decision", {"state": "research"},
                       "2026-11-11T14:00:00Z")
    _insert_manual_hashed_audit_event(
        log.conn, seq=2, timestamp="2026-11-11T13:00:00+00:00",
        previous=first, event_type="gate", body='{"act":false}')
    with pytest.raises(ValueError, match="timeline moved backward"):
        log.verify()
    with pytest.raises(ValueError, match="timeline moved backward"):
        log.append("continuation", {}, "2026-11-11T14:30:00Z")
    assert log.conn.execute("SELECT COUNT(*) FROM audit_events").fetchone()[0] == 2
    log.close()


def test_audit_rejects_hash_consistent_but_noncanonical_payload(tmp_path):
    log = AuditLog(tmp_path / "invalid-contract.db")
    first = log.append("decision", {"state": "research"},
                       "2026-11-11T14:00:00Z")
    _insert_manual_hashed_audit_event(
        log.conn, seq=2, timestamp="2026-11-11T14:01:00+00:00",
        previous=first, event_type="gate", body='{"act": false}')
    with pytest.raises(ValueError, match="invalid audit event chronology or payload"):
        log.verify()
    with pytest.raises(ValueError, match="invalid audit event chronology or payload"):
        log.append("next", {}, "2026-11-11T14:02:00Z")
    log.close()


def test_audit_append_rejects_prior_integrity_mutation_and_invalid_types(tmp_path):
    log = AuditLog(tmp_path / "prior-edit.db")
    assert log.verify()["verified"] is False
    with pytest.raises(ValueError, match="invalid audit event"):
        log.append(123, {}, "2026-11-11T14:00:00Z")
    with pytest.raises(ValueError, match="UTC timestamp"):
        log.append("decision", {}, "")
    log.append("decision", {"status": "research"}, "2026-11-11T14:00:00Z")
    log.conn.execute("DROP TRIGGER audit_no_update")
    log.conn.execute("UPDATE audit_events SET payload='{}' WHERE sequence=1")
    log.conn.commit()
    with pytest.raises(ValueError, match="audit event chain tampered"):
        log.append("gate", {"act": False}, "2026-11-11T14:01:00Z")
    assert log.conn.execute("SELECT COUNT(*) FROM audit_events").fetchone()[0] == 1
    log.close()
