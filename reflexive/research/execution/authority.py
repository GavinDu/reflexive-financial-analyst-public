"""Fail-closed execution authority and kill-switch governance.

This module can issue a narrowly scoped paper-order permit only. It contains
no broker adapter, credential loader or live execution capability.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_HASH = set("0123456789abcdef")


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()


def _clock(value: str) -> datetime:
    if not isinstance(value, str):
        raise TypeError("execution governance clock must be a string")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("invalid execution governance clock") from exc
    if parsed.tzinfo is None:
        raise ValueError("execution governance clock must be timezone-aware")
    return parsed


def _hash(value: object, field: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in _HASH for character in value)
    ):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")


class ExecutionMode(str, Enum):
    OFFLINE_SIMULATION = "OFFLINE_SIMULATION"
    HISTORICAL_BACKTEST = "HISTORICAL_BACKTEST"
    PAPER_TRADING = "PAPER_TRADING"


class KillSwitchReceipt(BaseModel):
    """One immutable transition in the global execution kill-switch ledger."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    generation: int = Field(ge=1)
    action: Literal["ACTIVATE", "CLEAR"]
    active: bool
    recorded_at: str
    reason: str = Field(min_length=1, max_length=500)
    operator_approved: bool
    risk_service_healthy: bool
    portfolio_reconciled: bool
    operator_approval_receipt_sha256: str | None = None
    risk_service_health_receipt_sha256: str | None = None
    portfolio_reconciliation_receipt_sha256: str | None = None
    previous_receipt_sha256: str | None = None
    receipt_sha256: str

    @model_validator(mode="after")
    def validate_transition(self):
        _clock(self.recorded_at)
        if not self.reason.strip():
            raise ValueError("kill-switch transition requires a reason")
        if self.active is not (self.action == "ACTIVATE"):
            raise ValueError("kill-switch active state does not match transition")
        if self.generation == 1 and (
            self.action != "ACTIVATE" or self.previous_receipt_sha256 is not None
        ):
            raise ValueError("kill-switch history must begin with a genesis activation")
        if self.generation > 1:
            _hash(self.previous_receipt_sha256, "previous kill-switch receipt")
        if self.action == "CLEAR":
            if not (
                self.operator_approved
                and self.risk_service_healthy
                and self.portfolio_reconciled
            ):
                raise ValueError("kill-switch clear requires explicit safe reauthorization")
            _hash(self.operator_approval_receipt_sha256, "kill-switch operator approval receipt")
            _hash(self.risk_service_health_receipt_sha256, "kill-switch risk health receipt")
            _hash(self.portfolio_reconciliation_receipt_sha256, "kill-switch portfolio reconciliation receipt")
        _hash(self.receipt_sha256, "kill-switch receipt")
        return self


def make_kill_switch_transition(
    previous: KillSwitchReceipt | None,
    *,
    action: Literal["ACTIVATE", "CLEAR"],
    recorded_at: str,
    reason: str,
    operator_approved: bool = False,
    risk_service_healthy: bool = False,
    portfolio_reconciled: bool = False,
    operator_approval_receipt_sha256: str | None = None,
    risk_service_health_receipt_sha256: str | None = None,
    portfolio_reconciliation_receipt_sha256: str | None = None,
) -> KillSwitchReceipt:
    """Append one hash-chained activation or explicitly authorized clear."""
    if action not in ("ACTIVATE", "CLEAR"):
        raise ValueError("unsupported kill-switch transition")
    if previous is None:
        if action != "ACTIVATE":
            raise PermissionError("kill switch must start active")
        generation = 1
        previous_hash = None
    else:
        if not isinstance(previous, KillSwitchReceipt):
            raise TypeError("previous kill-switch receipt must be typed")
        previous_payload = previous.model_dump(mode="json", exclude={"receipt_sha256"})
        if _digest(previous_payload) != previous.receipt_sha256:
            raise ValueError("previous kill-switch receipt checksum mismatch")
        KillSwitchReceipt.model_validate(previous.model_dump())
        if _clock(recorded_at) < _clock(previous.recorded_at):
            raise ValueError("kill-switch audit clock moved backward")
        if action == "ACTIVATE" and previous.active:
            raise ValueError("kill switch is already active")
        if action == "CLEAR" and not previous.active:
            raise ValueError("kill switch is already clear")
        if action == "CLEAR" and not (
            operator_approved and risk_service_healthy and portfolio_reconciled
        ):
            raise PermissionError("kill-switch clear requires explicit safe reauthorization")
        generation = previous.generation + 1
        previous_hash = previous.receipt_sha256
    payload = {
        "generation": generation,
        "action": action,
        "active": action == "ACTIVATE",
        "recorded_at": recorded_at,
        "reason": reason,
        "operator_approved": operator_approved,
        "risk_service_healthy": risk_service_healthy,
        "portfolio_reconciled": portfolio_reconciled,
        "operator_approval_receipt_sha256": operator_approval_receipt_sha256,
        "risk_service_health_receipt_sha256": risk_service_health_receipt_sha256,
        "portfolio_reconciliation_receipt_sha256": portfolio_reconciliation_receipt_sha256,
        "previous_receipt_sha256": previous_hash,
    }
    return KillSwitchReceipt(**payload, receipt_sha256=_digest(payload))


def verify_kill_switch_history(receipts: list[KillSwitchReceipt]) -> None:
    """Verify a complete, monotonic, append-only transition chain."""
    if not isinstance(receipts, list) or not receipts:
        raise ValueError("kill-switch history must include genesis activation")
    if len(receipts) > 10000:
        raise ValueError("kill-switch history exceeds audit limit")
    previous = None
    previous_time = None
    for item in receipts:
        if not isinstance(item, KillSwitchReceipt):
            raise TypeError("kill-switch history contains an untyped receipt")
        KillSwitchReceipt.model_validate(item.model_dump())
        payload = item.model_dump(mode="json", exclude={"receipt_sha256"})
        if _digest(payload) != item.receipt_sha256:
            raise ValueError("kill-switch receipt checksum mismatch")
        _clock(item.recorded_at)
        if previous is None:
            if (
                item.generation != 1
                or item.action != "ACTIVATE"
                or item.previous_receipt_sha256 is not None
            ):
                raise ValueError("invalid kill-switch genesis receipt")
        else:
            if (
                item.generation != previous.generation + 1
                or item.previous_receipt_sha256 != previous.receipt_sha256
                or item.active == previous.active
            ):
                raise ValueError("broken kill-switch transition chain")
            current_time = _clock(item.recorded_at)
            if current_time < previous_time:
                raise ValueError("kill-switch audit clock moved backward")
        previous = item
        previous_time = _clock(item.recorded_at)


class ExecutionAuthorityRequest(BaseModel):
    """Explicit paper-only order-release request; all safety facts are required."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    mode: ExecutionMode
    action: Literal["PAPER_ORDER_RELEASE", "BROKER_ORDER_RELEASE"]
    capabilities: tuple[str, ...] = ()
    operator_approved: bool = False
    operator_approval_receipt_sha256: str
    risk_approved: bool = False
    risk_authorization_receipt_sha256: str
    portfolio_reconciled: bool = False
    portfolio_reconciliation_receipt_sha256: str
    market_data_fresh: bool = False
    market_data_snapshot_sha256: str
    kill_switch_history: tuple[KillSwitchReceipt, ...]
    live_credentials_present: bool = False
    broker_execution_enabled: bool = False
    requested_at: str
    expires_at: str

    @field_validator("mode", mode="before")
    @classmethod
    def parse_explicit_mode(cls, value):
        if type(value) is str:
            try:
                return ExecutionMode(value)
            except ValueError as exc:
                raise ValueError("unsupported execution mode") from exc
        return value

    @model_validator(mode="after")
    def validate_request(self):
        requested = _clock(self.requested_at)
        expires = _clock(self.expires_at)
        if not timedelta(0) < expires - requested <= timedelta(seconds=60):
            raise ValueError("execution authority request expiry must be within 60 seconds")
        verify_kill_switch_history(list(self.kill_switch_history))
        _hash(self.operator_approval_receipt_sha256, "operator approval receipt")
        _hash(self.risk_authorization_receipt_sha256, "risk authorization receipt")
        _hash(self.portfolio_reconciliation_receipt_sha256, "portfolio reconciliation receipt")
        _hash(self.market_data_snapshot_sha256, "market-data snapshot")
        if len(set(self.capabilities)) != len(self.capabilities):
            raise ValueError("duplicate execution capability")
        if any(not item.strip() for item in self.capabilities):
            raise ValueError("execution capability cannot be blank")
        if self.broker_execution_enabled:
            raise ValueError("broker execution is disabled by architecture")
        return self


class PaperOrderPermit(BaseModel):
    """Auditable, non-transferable evidence of a paper-only release decision."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    schema_version: Literal["rfa/paper-order-permit/1"] = "rfa/paper-order-permit/1"
    mode: ExecutionMode
    capability: Literal["paper_order_release"] = "paper_order_release"
    requested_at: str
    expires_at: str
    operator_approved: Literal[True] = True
    operator_approval_receipt_sha256: str
    risk_approved: Literal[True] = True
    risk_authorization_receipt_sha256: str
    portfolio_reconciled: Literal[True] = True
    portfolio_reconciliation_receipt_sha256: str
    market_data_fresh: Literal[True] = True
    market_data_snapshot_sha256: str
    kill_switch_receipt_sha256: str
    kill_switch_generation: int = Field(ge=1)
    broker_execution_allowed: Literal[False] = False
    live_credentials_present: Literal[False] = False
    permit_sha256: str

    @model_validator(mode="after")
    def paper_only(self):
        if self.mode is not ExecutionMode.PAPER_TRADING:
            raise ValueError("paper permit requires PAPER_TRADING mode")
        requested = _clock(self.requested_at)
        expires = _clock(self.expires_at)
        if not timedelta(0) < expires - requested <= timedelta(seconds=60):
            raise ValueError("paper permit expiry must be within 60 seconds")
        _hash(self.operator_approval_receipt_sha256, "operator approval receipt")
        _hash(self.risk_authorization_receipt_sha256, "risk authorization receipt")
        _hash(self.portfolio_reconciliation_receipt_sha256, "portfolio reconciliation receipt")
        _hash(self.market_data_snapshot_sha256, "market-data snapshot")
        _hash(self.kill_switch_receipt_sha256, "paper permit kill-switch receipt")
        _hash(self.permit_sha256, "paper permit")
        return self


def authorize_order_release(
    request: ExecutionAuthorityRequest, *, now: str
) -> PaperOrderPermit:
    """Issue a currently valid paper-only permit; broker release is impossible."""
    if not isinstance(request, ExecutionAuthorityRequest):
        raise TypeError("validated execution authority request required")
    request = ExecutionAuthorityRequest.model_validate(request.model_dump())
    current = _clock(now)
    if current < _clock(request.requested_at) or current > _clock(request.expires_at):
        raise PermissionError("execution authority request is not currently valid")
    if request.action != "PAPER_ORDER_RELEASE":
        raise PermissionError("broker order release is prohibited")
    if request.mode is not ExecutionMode.PAPER_TRADING:
        raise PermissionError("order release requires explicit PAPER_TRADING mode")
    if "paper_order_release" not in request.capabilities:
        raise PermissionError("paper order-release capability is absent")
    if not request.operator_approved:
        raise PermissionError("explicit operator approval is required")
    if not request.risk_approved:
        raise PermissionError("central risk authorization is required")
    if not request.portfolio_reconciled:
        raise PermissionError("portfolio and outstanding orders are not reconciled")
    if not request.market_data_fresh:
        raise PermissionError("market data is missing or stale")
    latest_kill_switch = request.kill_switch_history[-1]
    if latest_kill_switch.active:
        raise PermissionError("execution kill switch is active")
    if request.live_credentials_present:
        raise PermissionError("live credentials must be isolated from paper execution")
    payload = {
        "schema_version": "rfa/paper-order-permit/1",
        "mode": request.mode.value,
        "capability": "paper_order_release",
        "requested_at": request.requested_at,
        "expires_at": request.expires_at,
        "operator_approved": request.operator_approved,
        "operator_approval_receipt_sha256": request.operator_approval_receipt_sha256,
        "risk_approved": request.risk_approved,
        "risk_authorization_receipt_sha256": request.risk_authorization_receipt_sha256,
        "portfolio_reconciled": request.portfolio_reconciled,
        "portfolio_reconciliation_receipt_sha256": request.portfolio_reconciliation_receipt_sha256,
        "market_data_fresh": request.market_data_fresh,
        "market_data_snapshot_sha256": request.market_data_snapshot_sha256,
        "kill_switch_receipt_sha256": latest_kill_switch.receipt_sha256,
        "kill_switch_generation": latest_kill_switch.generation,
        "live_credentials_present": request.live_credentials_present,
        "broker_execution_enabled": False,
    }
    return PaperOrderPermit(
        mode=request.mode,
        requested_at=request.requested_at,
        expires_at=request.expires_at,
        operator_approval_receipt_sha256=request.operator_approval_receipt_sha256,
        risk_authorization_receipt_sha256=request.risk_authorization_receipt_sha256,
        portfolio_reconciliation_receipt_sha256=request.portfolio_reconciliation_receipt_sha256,
        market_data_snapshot_sha256=request.market_data_snapshot_sha256,
        kill_switch_receipt_sha256=latest_kill_switch.receipt_sha256,
        kill_switch_generation=latest_kill_switch.generation,
        permit_sha256=_digest(payload),
    )


def verify_paper_order_permit(
    permit: PaperOrderPermit,
    *,
    now: str,
    kill_switch_history: list[KillSwitchReceipt] | tuple[KillSwitchReceipt, ...],
) -> None:
    """Verify permit integrity, expiry and the current kill-switch chain."""
    if not isinstance(permit, PaperOrderPermit):
        raise TypeError("validated paper order permit required")
    permit = PaperOrderPermit.model_validate(permit.model_dump())
    if not isinstance(kill_switch_history, (list, tuple)):
        raise TypeError("current kill-switch history must be supplied")
    verify_kill_switch_history(list(kill_switch_history))
    latest_kill_switch = kill_switch_history[-1]
    if latest_kill_switch.active:
        raise PermissionError("execution kill switch is active")
    if (
        latest_kill_switch.receipt_sha256 != permit.kill_switch_receipt_sha256
        or latest_kill_switch.generation != permit.kill_switch_generation
    ):
        raise PermissionError("paper permit was invalidated by a kill-switch transition")
    current = _clock(now)
    requested = _clock(permit.requested_at)
    expires = _clock(permit.expires_at)
    if current < requested or current > expires:
        raise PermissionError("paper order permit is not currently valid")
    payload = {
        "schema_version": permit.schema_version,
        "mode": permit.mode.value,
        "capability": permit.capability,
        "requested_at": permit.requested_at,
        "expires_at": permit.expires_at,
        "operator_approved": permit.operator_approved,
        "operator_approval_receipt_sha256": permit.operator_approval_receipt_sha256,
        "risk_approved": permit.risk_approved,
        "risk_authorization_receipt_sha256": permit.risk_authorization_receipt_sha256,
        "portfolio_reconciled": permit.portfolio_reconciled,
        "portfolio_reconciliation_receipt_sha256": permit.portfolio_reconciliation_receipt_sha256,
        "market_data_fresh": permit.market_data_fresh,
        "market_data_snapshot_sha256": permit.market_data_snapshot_sha256,
        "kill_switch_receipt_sha256": permit.kill_switch_receipt_sha256,
        "kill_switch_generation": permit.kill_switch_generation,
        "live_credentials_present": permit.live_credentials_present,
        "broker_execution_enabled": permit.broker_execution_allowed,
    }
    if _digest(payload) != permit.permit_sha256:
        raise ValueError("paper order permit checksum mismatch")
    if permit.broker_execution_allowed:
        raise PermissionError("paper permit cannot authorize broker execution")
