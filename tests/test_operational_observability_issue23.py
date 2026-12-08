from __future__ import annotations

import sqlite3
import stat
from dataclasses import replace

import pytest

from rfa.operations.observability import (
    OperationsLedger,
    evaluate_operational_alerts,
    make_run_receipt,
    _event_digest,
    _sha,
    verify_run_bundle,
    verify_run_receipt,
)

_HASH_A = "a" * 64
_GIT_SHA = "a" * 40
_HASH_B = "b" * 64
_HASH_C = "c" * 64


def _receipt(*, run_id="run-001", started="2026-12-01T14:00:00Z", finished="2026-12-01T14:01:00Z", status="SUCCEEDED"):
    return make_run_receipt(
        run_id=run_id,
        source_sha=_GIT_SHA,
        branch="feat/epic12-ops-observability-issue23",
        python_version="3.13.18",
        dependencies={"numpy": "2.5.5", "reflexive-financial-analyst": "0.1.0"},
        fixture_seed=20261206,
        fixture_sha256=_HASH_B,
        source_vintage_receipt_sha256s=(_HASH_C,),
        config_sha256=_HASH_A,
        execution_mode="OFFLINE_SIMULATION",
        status=status,
        started_at=started,
        finished_at=finished,
    )


def _ledger(tmp_path):
    private_dir = tmp_path / "operations"
    private_dir.mkdir(mode=0o700)
    return OperationsLedger(private_dir / "audit.sqlite3")


def test_run_receipt_is_content_addressed_and_stable_across_run_times():
    first = _receipt()
    second = _receipt(
        run_id="run-002",
        started="2026-12-02T14:00:00Z",
        finished="2026-12-02T14:01:00Z",
    )
    verify_run_receipt(first)
    verify_run_receipt(second)
    assert first.stable_run_sha256 == second.stable_run_sha256
    assert first.receipt_sha256 != second.receipt_sha256

    forged = replace(first, status="FAILED")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_run_receipt(forged)


def test_run_receipt_rejects_naive_clocks_unknown_modes_and_invalid_hashes():
    with pytest.raises(ValueError, match="timezone-aware"):
        _receipt(started="2026-12-01T14:00:00")
    with pytest.raises(ValueError, match="execution mode"):
        make_run_receipt(
            run_id="run-003",
            source_sha=_HASH_A,
            branch="main",
            python_version="3.13.18",
            dependencies={"numpy": "2.5.5"},
            fixture_seed=1,
            fixture_sha256=None,
            config_sha256=_HASH_A,
            execution_mode="LIVE",
            status="SUCCEEDED",
            started_at="2026-12-01T14:00:00Z",
            finished_at="2026-12-01T14:01:00Z",
        )
    with pytest.raises(ValueError, match="source_sha"):
        make_run_receipt(
            run_id="run-004",
            source_sha="not-a-sha",
            branch="main",
            python_version="3.13.18",
            dependencies={"numpy": "2.5.5"},
            fixture_seed=1,
            fixture_sha256=None,
            config_sha256=_HASH_A,
            execution_mode="PAPER_TRADING",
            status="FAILED",
            started_at="2026-12-01T14:00:00Z",
            finished_at="2026-12-01T14:01:00Z",
        )


def test_operations_ledger_is_private_durable_and_run_write_is_idempotent(tmp_path):
    ledger = _ledger(tmp_path)
    receipt = _receipt()
    ledger.record_run(receipt)
    ledger.record_run(receipt)
    assert ledger.run_receipt(receipt.run_id) == receipt
    assert stat.S_IMODE(ledger.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(ledger.path.parent.stat().st_mode) == 0o700

    conflicting = _receipt(status="FAILED")
    with pytest.raises(ValueError, match="different or altered receipt"):
        ledger.record_run(conflicting)


def test_event_chain_is_monotonic_idempotent_and_export_verifiable(tmp_path):
    ledger = _ledger(tmp_path)
    ledger.record_run(_receipt())
    first = ledger.append_event(
        run_id="run-001",
        event_id="event-001",
        event_time="2026-12-01T14:00:10Z",
        component="engine",
        event_type="engine.lifecycle",
        severity="INFO",
        correlation_id="corr-001",
        engine_id="vectorbt",
        payload={"status": "READY", "duration_ms": 15.5},
    )
    assert ledger.append_event(
        run_id="run-001",
        event_id="event-001",
        event_time="2026-12-01T14:00:10Z",
        component="engine",
        event_type="engine.lifecycle",
        severity="INFO",
        correlation_id="corr-001",
        engine_id="vectorbt",
        payload={"status": "READY", "duration_ms": 15.5},
    ) == first

    second = ledger.append_event(
        run_id="run-001",
        event_id="event-002",
        event_time="2026-12-01T14:00:11Z",
        component="risk",
        event_type="risk.decision",
        severity="WARNING",
        correlation_id="corr-001",
        order_id="paper-order-1",
        payload={"reason_code": "STALE_MARKET_DATA", "status": "REJECTED"},
    )
    assert second.sequence == 2
    assert second.previous_event_sha256 == first.event_sha256
    reopened = OperationsLedger(ledger.path)
    assert len(reopened.events("run-001")) == 2
    assert reopened.append_event(
        run_id="run-001",
        event_id="event-001",
        event_time="2026-12-01T14:00:10Z",
        component="engine",
        event_type="engine.lifecycle",
        severity="INFO",
        correlation_id="corr-001",
        engine_id="vectorbt",
        payload={"status": "READY", "duration_ms": 15.5},
    ) == first
    bundle = reopened.export_run_bundle("run-001")
    verify_run_bundle(bundle)

    tampered = {**bundle, "events": [bundle["events"][0], {**bundle["events"][1], "severity": "INFO"}]}
    with pytest.raises(ValueError, match="bundle checksum mismatch"):
        verify_run_bundle(tampered)

    duplicate_id = {
        **bundle,
        "events": [dict(bundle["events"][0]), dict(bundle["events"][1])],
    }
    duplicate_id["events"][1]["event_id"] = duplicate_id["events"][0]["event_id"]
    event_payload = {
        key: value
        for key, value in duplicate_id["events"][1].items()
        if key != "event_sha256"
    }
    duplicate_id["events"][1]["event_sha256"] = _event_digest(event_payload)
    bundle_payload = {
        key: value for key, value in duplicate_id.items() if key != "bundle_sha256"
    }
    duplicate_id["bundle_sha256"] = _sha(bundle_payload)
    with pytest.raises(ValueError, match="identifiers must be unique"):
        verify_run_bundle(duplicate_id)


def test_event_ledger_fails_closed_on_clock_regression_and_sensitive_payload(tmp_path):
    ledger = _ledger(tmp_path)
    ledger.record_run(_receipt())
    ledger.append_event(
        run_id="run-001",
        event_id="event-001",
        event_time="2026-12-01T14:00:10Z",
        component="provider",
        event_type="provider.health",
        severity="INFO",
        payload={"provider_state": "HEALTHY"},
    )
    with pytest.raises(ValueError, match="clock moved backward"):
        ledger.append_event(
            run_id="run-001",
            event_id="event-002",
            event_time="2026-12-01T14:00:09Z",
            component="provider",
            event_type="provider.health",
            severity="ERROR",
            payload={"provider_state": "FAILED"},
        )
    with pytest.raises(ValueError, match="unapproved payload field"):
        ledger.append_event(
            run_id="run-001",
            event_id="event-003",
            event_time="2026-12-01T14:00:11Z",
            component="provider",
            event_type="provider.health",
            severity="ERROR",
            payload={"api_key": "do-not-log"},
        )
    with pytest.raises(ValueError, match="unapproved payload field"):
        ledger.append_event(
            run_id="run-001",
            event_id="event-004",
            event_time="2026-12-01T14:00:11Z",
            component="provider",
            event_type="provider.health",
            severity="ERROR",
            payload={"raw_response": "sensitive provider payload"},
        )



def test_event_ledger_accepts_order_fill_fee_settlement_and_risk_records(tmp_path):
    ledger = _ledger(tmp_path)
    ledger.record_run(_receipt())
    event_rows = [
        ("order.lifecycle", {"order_state": "ACCEPTED", "quantity": 1}),
        ("fill", {"fill_count": 1, "price": 100.0, "quantity": 1}),
        ("fee", {"fee_amount": 0.5, "fee_currency": "USD", "commission": 0.5}),
        ("settlement", {"settlement_date": "2026-12-08", "settlement_status": "PENDING", "cash_delta": -100.5}),
        ("reconciliation", {"status": "MATCHED", "cash_delta": 0.0, "position_delta": 0.0}),
        ("risk.decision", {"status": "APPROVED", "risk_code": "WITHIN_LIMIT", "gross_exposure": 100.5, "limit": 200.0}),
        ("portfolio.lifecycle", {"status": "RECONCILED", "net_exposure": 100.5}),
    ]
    for index, (event_type, payload) in enumerate(event_rows, start=1):
        ledger.append_event(
            run_id="run-001",
            event_id=f"lifecycle-{index:02d}",
            event_time=f"2026-12-01T14:01:{index:02d}Z",
            component="paper-execution",
            event_type=event_type,
            severity="INFO",
            correlation_id="corr-paper-1",
            engine_id="nautilus",
            strategy_id="synthetic-strategy",
            order_id="paper-order-1",
            payload=payload,
        )
    assert [event.event_type for event in ledger.events("run-001")] == [
        item[0] for item in event_rows
    ]



def test_event_chain_detects_privileged_database_tampering(tmp_path):
    ledger = _ledger(tmp_path)
    ledger.record_run(_receipt())
    ledger.append_event(
        run_id="run-001",
        event_id="event-001",
        event_time="2026-12-01T14:00:10Z",
        component="engine",
        event_type="engine.lifecycle",
        severity="INFO",
        payload={"status": "READY"},
    )
    connection = sqlite3.connect(ledger.path)
    try:
        connection.execute("DROP TRIGGER run_events_no_update")
        connection.execute(
            "UPDATE run_events SET severity = 'ERROR' WHERE run_id = 'run-001'"
        )
        connection.commit()
    finally:
        connection.close()
    with pytest.raises(ValueError, match="event checksum mismatch"):
        ledger.events("run-001")


def test_operations_ledger_rejects_insecure_paths(tmp_path):
    with pytest.raises(ValueError, match="filesystem path"):
        OperationsLedger(":memory:")
    insecure = tmp_path / "public"
    insecure.mkdir(mode=0o755)
    with pytest.raises(PermissionError, match="directory must be private"):
        OperationsLedger(insecure / "audit.sqlite3")


def test_operational_alerts_are_deterministic_and_actionable():
    alerts = evaluate_operational_alerts(
        {
            "data_age_ms": 180_000,
            "clock_drift_ms": 1_500,
            "queue_depth": 10,
            "retry_count": 11,
            "error_rate": 0.1,
            "stuck_orders": 1,
            "reconciliation_mismatch_count": 0,
            "risk_limit_breach_count": 1,
            "engine_healthy": True,
            "provider_healthy": False,
        }
    )
    by_code = {alert.code: alert for alert in alerts}
    assert set(by_code) == {
        "stale_market_data",
        "clock_drift",
        "retry_storm",
        "provider_error_rate",
        "stuck_orders",
        "risk_limit_breach",
        "provider_unhealthy",
    }
    assert by_code["stuck_orders"].severity == "CRITICAL"
    assert "Halt new order release" in by_code["stuck_orders"].operator_action
    assert by_code["provider_unhealthy"].severity == "HIGH"
    reconciliation_alerts = evaluate_operational_alerts(
        {
            "reconciliation_mismatch_count": 1,
            "queue_depth": 1_200,
            "engine_healthy": False,
        }
    )
    assert {alert.code for alert in reconciliation_alerts} == {
        "reconciliation_mismatch",
        "queue_backlog",
        "engine_unhealthy",
    }

    with pytest.raises(ValueError, match="unknown operational metrics"):
        evaluate_operational_alerts({"account_id": 123})
    with pytest.raises(ValueError, match="finite nonnegative"):
        evaluate_operational_alerts({"data_age_ms": float("nan")})
