from __future__ import annotations

import pytest
from pydantic import ValidationError

from reflexive.research.execution.authority import (
    ExecutionAuthorityRequest,
    ExecutionMode,
    authorize_order_release,
    make_kill_switch_transition,
    verify_kill_switch_history,
    verify_paper_order_permit,
)


def _kill_switch_history(*, active=False):
    genesis = make_kill_switch_transition(
        None,
        action="ACTIVATE",
        recorded_at="2026-12-01T14:00:00Z",
        reason="initial fail-closed state",
    )
    if active:
        return (genesis,)
    cleared = make_kill_switch_transition(
        genesis,
        action="CLEAR",
        recorded_at="2026-12-01T14:01:00Z",
        reason="explicitly authorized paper test fixture",
        operator_approved=True,
        risk_service_healthy=True,
        portfolio_reconciled=True,
    )
    return (genesis, cleared)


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
        "kill_switch_history": _kill_switch_history(),
        "live_credentials_present": False,
        "broker_execution_enabled": False,
        "requested_at": "2026-12-01T14:30:00Z",
        "expires_at": "2026-12-01T14:30:30Z",
    }
    values.update(changes)
    return ExecutionAuthorityRequest(**values)


def test_only_explicit_paper_mode_can_issue_a_non_broker_permit():
    permit = authorize_order_release(_request(), now="2026-12-01T14:30:15Z")
    assert permit.mode is ExecutionMode.PAPER_TRADING
    assert permit.broker_execution_allowed is False
    assert permit.live_credentials_present is False
    assert permit.capability == "paper_order_release"
    verify_paper_order_permit(
        permit,
        now="2026-12-01T14:30:15Z",
        kill_switch_history=_kill_switch_history(),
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
        ({"kill_switch_history": _kill_switch_history(active=True)}, "kill switch is active"),
        ({"live_credentials_present": True}, "credentials must be isolated"),
    ],
)
def test_missing_or_unsafe_authority_facts_fail_closed(changes, message):
    with pytest.raises(PermissionError, match=message):
        authorize_order_release(_request(**changes), now="2026-12-01T14:30:15Z")


def test_canonical_mode_string_is_accepted_but_unknown_live_mode_is_rejected():
    assert _request(mode="PAPER_TRADING").mode is ExecutionMode.PAPER_TRADING
    with pytest.raises(ValidationError):
        _request(mode="LIVE")
    with pytest.raises(ValidationError, match="disabled by architecture"):
        _request(broker_execution_enabled=True)


def test_permit_tampering_is_detected_and_cannot_enable_broker_execution():
    permit = authorize_order_release(_request(), now="2026-12-01T14:30:15Z")
    altered = permit.model_copy(update={"requested_at": "2026-12-01T14:30:10Z"})
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_paper_order_permit(
            altered,
            now="2026-12-01T14:30:15Z",
            kill_switch_history=_kill_switch_history(),
        )
    altered_risk = permit.model_copy(
        update={"risk_authorization_receipt_sha256": "e" * 64}
    )
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_paper_order_permit(
            altered_risk,
            now="2026-12-01T14:30:15Z",
            kill_switch_history=_kill_switch_history(),
        )
    forged = permit.model_copy(update={"broker_execution_allowed": True})
    with pytest.raises(ValidationError):
        verify_paper_order_permit(
            forged,
            now="2026-12-01T14:30:15Z",
            kill_switch_history=_kill_switch_history(),
        )


def test_kill_switch_starts_active_and_clear_requires_explicit_reauthorization():
    active = make_kill_switch_transition(
        None,
        action="ACTIVATE",
        recorded_at="2026-12-01T14:00:00Z",
        reason="startup default fail-closed",
    )
    assert active.active is True
    verify_kill_switch_history([active])

    with pytest.raises(PermissionError, match="explicit safe reauthorization"):
        make_kill_switch_transition(
            active,
            action="CLEAR",
            recorded_at="2026-12-01T14:01:00Z",
            reason="attempted automatic resume",
        )

    cleared = make_kill_switch_transition(
        active,
        action="CLEAR",
        recorded_at="2026-12-01T14:02:00Z",
        reason="operator-approved recovery after reconciliation",
        operator_approved=True,
        risk_service_healthy=True,
        portfolio_reconciled=True,
    )
    assert cleared.active is False
    assert cleared.previous_receipt_sha256 == active.receipt_sha256
    verify_kill_switch_history([active, cleared])


def test_kill_switch_reactivation_is_chained_and_auditable():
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
    )
    reactivated = make_kill_switch_transition(
        cleared,
        action="ACTIVATE",
        recorded_at="2026-12-01T14:03:00Z",
        reason="new data-quality incident",
    )
    assert reactivated.active is True
    assert reactivated.generation == 3
    verify_kill_switch_history([active, cleared, reactivated])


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
        )


def test_kill_switch_history_rejects_broken_chain_and_unauthorized_clear():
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
    )
    reactivated = make_kill_switch_transition(
        cleared,
        action="ACTIVATE",
        recorded_at="2026-12-01T14:03:00Z",
        reason="reactivation after recovery",
    )
    with pytest.raises(ValueError, match="broken kill-switch transition chain"):
        verify_kill_switch_history([active, reactivated])


def test_expired_or_future_paper_permits_cannot_be_reused():
    permit = authorize_order_release(_request(), now="2026-12-01T14:30:15Z")
    with pytest.raises(PermissionError, match="not currently valid"):
        verify_paper_order_permit(
            permit,
            now="2026-12-01T14:31:00Z",
            kill_switch_history=_kill_switch_history(),
        )
    with pytest.raises(PermissionError, match="not currently valid"):
        verify_paper_order_permit(
            permit,
            now="2026-12-01T14:29:59Z",
            kill_switch_history=_kill_switch_history(),
        )


def test_execution_request_rejects_unbounded_authorization_lifetime():
    with pytest.raises(ValidationError, match="within 60 seconds"):
        _request(expires_at="2026-12-01T14:35:00Z")


def test_expired_execution_request_cannot_mint_a_new_permit():
    with pytest.raises(PermissionError, match="not currently valid"):
        authorize_order_release(
            _request(),
            now="2026-12-01T14:31:00Z",
        )


def test_kill_switch_reactivation_invalidates_an_existing_paper_permit():
    history = _kill_switch_history()
    permit = authorize_order_release(
        _request(), now="2026-12-01T14:30:15Z"
    )
    reactivated = make_kill_switch_transition(
        history[-1],
        action="ACTIVATE",
        recorded_at="2026-12-01T14:02:00Z",
        reason="new data-quality incident",
    )
    current_history = (*history, reactivated)
    with pytest.raises(PermissionError, match="kill switch is active"):
        verify_paper_order_permit(
            permit,
            now="2026-12-01T14:30:15Z",
            kill_switch_history=current_history,
        )


def test_paper_authority_requires_content_addressed_risk_and_state_evidence():
    with pytest.raises(ValidationError, match="risk authorization receipt"):
        _request(risk_authorization_receipt_sha256="unknown")
