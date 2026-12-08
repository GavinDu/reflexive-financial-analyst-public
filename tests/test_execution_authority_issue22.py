from __future__ import annotations

import sqlite3

import pytest
from pydantic import ValidationError

from reflexive.research.execution.authority import (
    ExecutionAuthorityRequest,
    ExecutionMode,
    KillSwitchLedger,
    authorize_order_release,
    make_kill_switch_transition,
    verify_kill_switch_history,
    verify_paper_order_permit,
)


def _ledger(path, *, clear=True):
    ledger = KillSwitchLedger(
        path, initial_recorded_at="2026-12-01T14:00:00Z"
    )
    if clear:
        ledger.clear(
            recorded_at="2026-12-01T14:01:00Z",
            reason="explicitly authorized paper test fixture",
            operator_approved=True,
            risk_service_healthy=True,
            portfolio_reconciled=True,
            operator_approval_receipt_sha256="a" * 64,
            risk_service_health_receipt_sha256="b" * 64,
            portfolio_reconciliation_receipt_sha256="c" * 64,
        )
    return ledger


def _request(**changes):
    values = {
        "mode": ExecutionMode.PAPER_TRADING,
        "action": "PAPER_ORDER_RELEASE",
        "capabilities": ("paper_order_release",),
        "operator_approved": True,
        "operator_approval_receipt_sha256": "a" * 64,
        "risk_approved": True,
        "risk_authorization_receipt_sha256": "b" * 64,
        "portfolio_reconciled": True,
        "portfolio_reconciliation_receipt_sha256": "c" * 64,
        "market_data_fresh": True,
        "market_data_snapshot_sha256": "d" * 64,
        "live_credentials_present": False,
        "broker_execution_enabled": False,
        "requested_at": "2026-12-01T14:30:00Z",
        "expires_at": "2026-12-01T14:30:30Z",
    }
    values.update(changes)
    return ExecutionAuthorityRequest(**values)


def test_only_explicit_paper_mode_can_issue_a_non_broker_permit(tmp_path):
    ledger = _ledger(tmp_path / "kill-switch.sqlite3")
    permit = authorize_order_release(
        _request(), now="2026-12-01T14:30:15Z", kill_switch_ledger=ledger
    )
    assert permit.mode is ExecutionMode.PAPER_TRADING
    assert permit.broker_execution_allowed is False
    assert permit.live_credentials_present is False
    assert permit.capability == "paper_order_release"
    verify_paper_order_permit(
        permit,
        now="2026-12-01T14:30:15Z",
        kill_switch_ledger=ledger,
    )


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"mode": ExecutionMode.OFFLINE_SIMULATION}, "PAPER_TRADING"),
        ({"mode": ExecutionMode.HISTORICAL_BACKTEST}, "PAPER_TRADING"),
        ({"action": "BROKER_ORDER_RELEASE"}, "broker order release is prohibited"),
        ({"capabilities": ()}, "capability is absent"),
        ({"operator_approved": False}, "operator approval"),
        ({"risk_approved": False}, "central risk"),
        ({"portfolio_reconciled": False}, "not reconciled"),
        ({"market_data_fresh": False}, "missing or stale"),
        ({"live_credentials_present": True}, "credentials must be isolated"),
    ],
)
def test_missing_or_unsafe_authority_facts_fail_closed(changes, message, tmp_path):
    ledger = _ledger(tmp_path / "kill-switch.sqlite3")
    with pytest.raises(PermissionError, match=message):
        authorize_order_release(
            _request(**changes),
            now="2026-12-01T14:30:15Z",
            kill_switch_ledger=ledger,
        )


def test_canonical_mode_string_is_accepted_but_unknown_live_mode_is_rejected():
    assert _request(mode="PAPER_TRADING").mode is ExecutionMode.PAPER_TRADING
    with pytest.raises(ValidationError):
        _request(mode="LIVE")
    with pytest.raises(ValidationError, match="disabled by architecture"):
        _request(broker_execution_enabled=True)


def test_persisted_active_kill_switch_denies_release(tmp_path):
    ledger = _ledger(tmp_path / "kill-switch.sqlite3", clear=False)
    assert ledger.current().active is True
    with pytest.raises(PermissionError, match="kill switch is active"):
        authorize_order_release(
            _request(),
            now="2026-12-01T14:30:15Z",
            kill_switch_ledger=ledger,
        )


def test_permit_tampering_is_detected_and_cannot_enable_broker_execution(tmp_path):
    ledger = _ledger(tmp_path / "kill-switch.sqlite3")
    permit = authorize_order_release(
        _request(), now="2026-12-01T14:30:15Z", kill_switch_ledger=ledger
    )
    altered = permit.model_copy(update={"requested_at": "2026-12-01T14:30:10Z"})
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_paper_order_permit(
            altered, now="2026-12-01T14:30:15Z", kill_switch_ledger=ledger
        )
    altered_risk = permit.model_copy(
        update={"risk_authorization_receipt_sha256": "e" * 64}
    )
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_paper_order_permit(
            altered_risk, now="2026-12-01T14:30:15Z", kill_switch_ledger=ledger
        )
    forged = permit.model_copy(update={"broker_execution_allowed": True})
    with pytest.raises(ValidationError):
        verify_paper_order_permit(
            forged, now="2026-12-01T14:30:15Z", kill_switch_ledger=ledger
        )


def test_kill_switch_ledger_starts_active_and_clear_requires_evidence(tmp_path):
    path = tmp_path / "kill-switch.sqlite3"
    ledger = KillSwitchLedger(path, initial_recorded_at="2026-12-01T14:00:00Z")
    assert ledger.current().active is True
    with pytest.raises(PermissionError, match="explicit safe reauthorization"):
        ledger.clear(
            recorded_at="2026-12-01T14:01:00Z",
            reason="attempted automatic resume",
            operator_approved=False,
            risk_service_healthy=True,
            portfolio_reconciled=True,
            operator_approval_receipt_sha256="a" * 64,
            risk_service_health_receipt_sha256="b" * 64,
            portfolio_reconciliation_receipt_sha256="c" * 64,
        )
    cleared = ledger.clear(
        recorded_at="2026-12-01T14:02:00Z",
        reason="operator-approved recovery after reconciliation",
        operator_approved=True,
        risk_service_healthy=True,
        portfolio_reconciled=True,
        operator_approval_receipt_sha256="a" * 64,
        risk_service_health_receipt_sha256="b" * 64,
        portfolio_reconciliation_receipt_sha256="c" * 64,
    )
    assert cleared.active is False
    reopened = KillSwitchLedger(path, initial_recorded_at="2026-12-01T14:00:00Z")
    assert reopened.history() == [ledger.history()[0], cleared]


def test_kill_switch_reactivation_invalidates_existing_paper_permit(tmp_path):
    ledger = _ledger(tmp_path / "kill-switch.sqlite3")
    permit = authorize_order_release(
        _request(), now="2026-12-01T14:30:15Z", kill_switch_ledger=ledger
    )
    activated = ledger.activate(
        recorded_at="2026-12-01T14:03:00Z",
        reason="new data-quality incident",
    )
    assert activated.active is True
    with pytest.raises(PermissionError, match="kill switch is active"):
        verify_paper_order_permit(
            permit, now="2026-12-01T14:30:15Z", kill_switch_ledger=ledger
        )


def test_kill_switch_ledger_detects_persisted_tampering(tmp_path):
    path = tmp_path / "kill-switch.sqlite3"
    ledger = _ledger(path)
    connection = sqlite3.connect(path)
    try:
        connection.execute(
            "UPDATE kill_switch_transitions SET reason = ? WHERE generation = 2",
            ("forged recovery",),
        )
        connection.commit()
    finally:
        connection.close()
    with pytest.raises(ValueError, match="checksum mismatch"):
        ledger.history()


def test_kill_switch_chain_rejects_tampering_and_clock_regression():
    active = make_kill_switch_transition(
        None,
        action="ACTIVATE",
        recorded_at="2026-12-01T14:00:00Z",
        reason="initial halt",
    )
    forged = active.model_copy(update={"reason": "forged reason"})
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_kill_switch_history([forged])

    with pytest.raises(ValueError, match="audit clock moved backward"):
        make_kill_switch_transition(
            active,
            action="CLEAR",
            recorded_at="2026-12-01T13:59:00Z",
            reason="invalid recovery time",
            operator_approved=True,
            risk_service_healthy=True,
            portfolio_reconciled=True,
            operator_approval_receipt_sha256="a" * 64,
            risk_service_health_receipt_sha256="b" * 64,
            portfolio_reconciliation_receipt_sha256="c" * 64,
        )


def test_kill_switch_history_rejects_broken_chain():
    active = make_kill_switch_transition(
        None,
        action="ACTIVATE",
        recorded_at="2026-12-01T14:00:00Z",
        reason="initial halt",
    )
    cleared = make_kill_switch_transition(
        active,
        action="CLEAR",
        recorded_at="2026-12-01T14:02:00Z",
        reason="approved recovery",
        operator_approved=True,
        risk_service_healthy=True,
        portfolio_reconciled=True,
        operator_approval_receipt_sha256="a" * 64,
        risk_service_health_receipt_sha256="b" * 64,
        portfolio_reconciliation_receipt_sha256="c" * 64,
    )
    reactivated = make_kill_switch_transition(
        cleared,
        action="ACTIVATE",
        recorded_at="2026-12-01T14:03:00Z",
        reason="reactivation after recovery",
    )
    with pytest.raises(ValueError, match="broken kill-switch transition chain"):
        verify_kill_switch_history([active, reactivated])


def test_expired_or_future_paper_permits_cannot_be_reused(tmp_path):
    ledger = _ledger(tmp_path / "kill-switch.sqlite3")
    permit = authorize_order_release(
        _request(), now="2026-12-01T14:30:15Z", kill_switch_ledger=ledger
    )
    with pytest.raises(PermissionError, match="not currently valid"):
        verify_paper_order_permit(
            permit, now="2026-12-01T14:31:00Z", kill_switch_ledger=ledger
        )
    with pytest.raises(PermissionError, match="not currently valid"):
        verify_paper_order_permit(
            permit, now="2026-12-01T14:29:59Z", kill_switch_ledger=ledger
        )


def test_execution_request_rejects_unbounded_authorization_lifetime():
    with pytest.raises(ValidationError, match="within 60 seconds"):
        _request(expires_at="2026-12-01T14:35:00Z")


def test_expired_execution_request_cannot_mint_a_new_permit(tmp_path):
    ledger = _ledger(tmp_path / "kill-switch.sqlite3")
    with pytest.raises(PermissionError, match="not currently valid"):
        authorize_order_release(
            _request(),
            now="2026-12-01T14:31:00Z",
            kill_switch_ledger=ledger,
        )


def test_paper_authority_requires_content_addressed_risk_and_state_evidence():
    with pytest.raises(ValidationError, match="risk authorization receipt"):
        _request(risk_authorization_receipt_sha256="unknown")
