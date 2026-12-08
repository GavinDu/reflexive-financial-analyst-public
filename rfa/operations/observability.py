"""Durable, redacted operational receipts, event chains and actionable alerts.

This module provides local integrity and diagnostic contracts. A SHA-256
checksum is not a digital signature, trusted clock, WORM store or external
identity attestation. Production custody and remote alert delivery remain
deployment responsibilities.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import stat
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

_HASH = re.compile(r"[0-9a-f]{64}")
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_SAFE_BRANCH = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,254}")
_EXECUTION_MODES = {"OFFLINE_SIMULATION", "HISTORICAL_BACKTEST", "PAPER_TRADING"}
_RUN_STATUSES = {"SUCCEEDED", "FAILED", "INTERRUPTED"}
_SEVERITIES = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
_EVENT_TYPES = {
    "engine.lifecycle",
    "provider.health",
    "data.freshness",
    "data.quality",
    "risk.decision",
    "portfolio.lifecycle",
    "order.lifecycle",
    "fee",
    "settlement",
    "fill",
    "reconciliation",
    "recovery",
    "metric.snapshot",
    "incident",
    "e2e.stage",
}
_PAYLOAD_FIELDS = {
    "status",
    "reason_code",
    "error_code",
    "error_type",
    "latency_ms",
    "duration_ms",
    "data_age_ms",
    "clock_drift_ms",
    "queue_depth",
    "retry_count",
    "error_rate",
    "stuck_orders",
    "reconciliation_mismatch_count",
    "risk_limit_breach_count",
    "fill_count",
    "fee_amount",
    "fee_currency",
    "settlement_date",
    "settlement_status",
    "cash_delta",
    "position_delta",
    "quantity",
    "price",
    "notional",
    "commission",
    "slippage",
    "symbol",
    "instrument_id",
    "gross_exposure",
    "net_exposure",
    "drawdown",
    "limit",
    "observed",
    "risk_code",
    "order_state",
    "provider_state",
    "engine_state",
    "resource",
    "attempt",
    "rows",
    "records",
}
_METRIC_FIELDS = {
    "data_age_ms",
    "clock_drift_ms",
    "queue_depth",
    "retry_count",
    "error_rate",
    "stuck_orders",
    "reconciliation_mismatch_count",
    "risk_limit_breach_count",
    "engine_healthy",
    "provider_healthy",
}
_SENSITIVE_FRAGMENTS = (
    "secret",
    "password",
    "token",
    "credential",
    "authorization",
    "api_key",
    "access_key",
    "private_key",
    "account_id",
    "account_number",
    "email",
)


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha(value: object) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _check_sha(value: str, field: str) -> None:
    if not isinstance(value, str) or not _HASH.fullmatch(value):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")


def _check_source_sha(value: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", value):
        raise ValueError("source_sha must be a lowercase Git commit digest")


def _check_id(value: str, field: str) -> None:
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value):
        raise ValueError(f"{field} must be a bounded non-sensitive identifier")


def _check_branch(value: str) -> None:
    if (
        not isinstance(value, str)
        or not _SAFE_BRANCH.fullmatch(value)
        or ".." in value
        or value.endswith("/")
    ):
        raise ValueError("branch must be a bounded repository branch name")


def _utc(value: str, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be an ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field} must be a valid ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return parsed.astimezone(UTC).isoformat()


def _run_stable_payload(
    *,
    source_sha: str,
    branch: str,
    python_version: str,
    dependencies: tuple[tuple[str, str], ...],
    fixture_seed: int | None,
    fixture_sha256: str | None,
    source_vintage_receipt_sha256s: tuple[str, ...],
    config_sha256: str,
    execution_mode: str,
    status: str,
) -> dict:
    return {
        "schema": "rfa/operational-run-stable/1",
        "source_sha": source_sha,
        "branch": branch,
        "python_version": python_version,
        "dependencies": [list(item) for item in dependencies],
        "fixture_seed": fixture_seed,
        "fixture_sha256": fixture_sha256,
        "source_vintage_receipt_sha256s": list(source_vintage_receipt_sha256s),
        "config_sha256": config_sha256,
        "execution_mode": execution_mode,
        "status": status,
    }


@dataclass(frozen=True, slots=True)
class RunReceipt:
    """Immutable versioned run receipt with a stable comparability digest."""

    run_id: str
    source_sha: str
    branch: str
    python_version: str
    dependencies: tuple[tuple[str, str], ...]
    fixture_seed: int | None
    fixture_sha256: str | None
    source_vintage_receipt_sha256s: tuple[str, ...]
    config_sha256: str
    execution_mode: str
    status: str
    started_at: str
    finished_at: str
    stable_run_sha256: str
    receipt_sha256: str

    def payload(self) -> dict:
        return {
            "schema": "rfa/operational-run-receipt/1",
            "run_id": self.run_id,
            "source_sha": self.source_sha,
            "branch": self.branch,
            "python_version": self.python_version,
            "dependencies": [list(item) for item in self.dependencies],
            "fixture_seed": self.fixture_seed,
            "fixture_sha256": self.fixture_sha256,
            "source_vintage_receipt_sha256s": list(self.source_vintage_receipt_sha256s),
            "config_sha256": self.config_sha256,
            "execution_mode": self.execution_mode,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "stable_run_sha256": self.stable_run_sha256,
        }

    def as_dict(self) -> dict:
        return {**self.payload(), "receipt_sha256": self.receipt_sha256}


def make_run_receipt(
    *,
    run_id: str,
    source_sha: str,
    branch: str,
    python_version: str,
    dependencies: Mapping[str, str],
    fixture_seed: int | None,
    fixture_sha256: str | None,
    source_vintage_receipt_sha256s: tuple[str, ...] = (),
    config_sha256: str,
    execution_mode: str,
    status: str,
    started_at: str,
    finished_at: str,
) -> RunReceipt:
    _check_id(run_id, "run_id")
    _check_branch(branch)
    _check_source_sha(source_sha)
    _check_sha(config_sha256, "config_sha256")
    if fixture_sha256 is not None:
        _check_sha(fixture_sha256, "fixture_sha256")
    if fixture_seed is not None and type(fixture_seed) is not int:
        raise TypeError("fixture_seed must be an integer or None")
    if not isinstance(python_version, str) or not python_version.strip():
        raise ValueError("python_version is required")
    if not isinstance(dependencies, Mapping) or not dependencies:
        raise ValueError("run receipt requires dependency versions")
    normalized_dependencies = tuple(sorted(dependencies.items()))
    for name, version in normalized_dependencies:
        _check_id(name, "dependency name")
        if not isinstance(version, str) or not version.strip():
            raise ValueError("dependency version is required")
    if execution_mode not in _EXECUTION_MODES:
        raise ValueError("unsupported operational execution mode")
    if status not in _RUN_STATUSES:
        raise ValueError("unsupported operational run status")
    vintages = tuple(source_vintage_receipt_sha256s)
    for digest in vintages:
        _check_sha(digest, "source vintage receipt")
    if len(set(vintages)) != len(vintages):
        raise ValueError("duplicate source vintage receipt digest")
    started = _utc(started_at, "started_at")
    finished = _utc(finished_at, "finished_at")
    if datetime.fromisoformat(finished) < datetime.fromisoformat(started):
        raise ValueError("run finished before it started")
    stable_payload = _run_stable_payload(
        source_sha=source_sha,
        branch=branch,
        python_version=python_version,
        dependencies=normalized_dependencies,
        fixture_seed=fixture_seed,
        fixture_sha256=fixture_sha256,
        source_vintage_receipt_sha256s=vintages,
        config_sha256=config_sha256,
        execution_mode=execution_mode,
        status=status,
    )
    stable_sha = _sha(stable_payload)
    provisional = RunReceipt(
        run_id=run_id,
        source_sha=source_sha,
        branch=branch,
        python_version=python_version,
        dependencies=normalized_dependencies,
        fixture_seed=fixture_seed,
        fixture_sha256=fixture_sha256,
        source_vintage_receipt_sha256s=vintages,
        config_sha256=config_sha256,
        execution_mode=execution_mode,
        status=status,
        started_at=started,
        finished_at=finished,
        stable_run_sha256=stable_sha,
        receipt_sha256="0" * 64,
    )
    return replace(provisional, receipt_sha256=_sha(provisional.payload()))


def verify_run_receipt(receipt: RunReceipt) -> None:
    if not isinstance(receipt, RunReceipt):
        raise TypeError("run receipt must be a RunReceipt")
    rebuilt = make_run_receipt(
        run_id=receipt.run_id,
        source_sha=receipt.source_sha,
        branch=receipt.branch,
        python_version=receipt.python_version,
        dependencies=dict(receipt.dependencies),
        fixture_seed=receipt.fixture_seed,
        fixture_sha256=receipt.fixture_sha256,
        source_vintage_receipt_sha256s=receipt.source_vintage_receipt_sha256s,
        config_sha256=receipt.config_sha256,
        execution_mode=receipt.execution_mode,
        status=receipt.status,
        started_at=receipt.started_at,
        finished_at=receipt.finished_at,
    )
    if rebuilt.stable_run_sha256 != receipt.stable_run_sha256:
        raise ValueError("stable run receipt checksum mismatch")
    if rebuilt.receipt_sha256 != receipt.receipt_sha256:
        raise ValueError("run receipt checksum mismatch")


def _safe_payload(payload: Mapping[str, object]) -> str:
    if not isinstance(payload, Mapping) or len(payload) > 40:
        raise ValueError("operational event payload must be a bounded mapping")
    normalized = {}
    for key, value in payload.items():
        if not isinstance(key, str) or key not in _PAYLOAD_FIELDS:
            raise ValueError("operational event contains an unapproved payload field")
        lowered = key.lower()
        if any(fragment in lowered for fragment in _SENSITIVE_FRAGMENTS):
            raise ValueError("sensitive operational payload field is prohibited")
        if isinstance(value, str):
            if not _SAFE_ID.fullmatch(value):
                raise ValueError("operational event strings must be bounded reason codes")
        elif type(value) in (int, bool) or value is None:
            pass
        elif type(value) is float:
            if not math.isfinite(value):
                raise ValueError("operational event numeric payload must be finite")
        else:
            raise TypeError("operational event values must be bounded scalar values")
        normalized[key] = value
    return _canonical(normalized).decode("utf-8")


@dataclass(frozen=True, slots=True)
class RunEvent:
    """Append-only structured operational event linked into a per-run hash chain."""

    run_id: str
    sequence: int
    event_id: str
    event_time: str
    component: str
    event_type: str
    severity: str
    correlation_id: str | None
    engine_id: str | None
    strategy_id: str | None
    data_ingestion_id: str | None
    order_id: str | None
    trace_id: str | None
    payload_json: str
    previous_event_sha256: str | None
    event_sha256: str

    def payload(self) -> dict:
        return {
            "schema": "rfa/operational-event/1",
            "run_id": self.run_id,
            "sequence": self.sequence,
            "event_id": self.event_id,
            "event_time": self.event_time,
            "component": self.component,
            "event_type": self.event_type,
            "severity": self.severity,
            "correlation_id": self.correlation_id,
            "engine_id": self.engine_id,
            "strategy_id": self.strategy_id,
            "data_ingestion_id": self.data_ingestion_id,
            "order_id": self.order_id,
            "trace_id": self.trace_id,
            "payload": json.loads(self.payload_json),
            "previous_event_sha256": self.previous_event_sha256,
        }

    def as_dict(self) -> dict:
        return {**self.payload(), "event_sha256": self.event_sha256}


def _event_digest(payload: dict) -> str:
    return _sha(payload)


def _verify_event_chain(events: list[RunEvent]) -> None:
    previous = None
    previous_time = None
    event_ids = set()
    for sequence, event in enumerate(events, start=1):
        if type(event.sequence) is not int or event.sequence != sequence:
            raise ValueError("operational event sequence is not contiguous")
        _check_id(event.run_id, "event run_id")
        _check_id(event.event_id, "event_id")
        if event.event_id in event_ids:
            raise ValueError("operational event identifiers must be unique within a run")
        event_ids.add(event.event_id)
        _check_id(event.component, "component")
        if event.event_type not in _EVENT_TYPES or event.severity not in _SEVERITIES:
            raise ValueError("operational event type or severity is invalid")
        for value, field in (
            (event.correlation_id, "correlation_id"),
            (event.engine_id, "engine_id"),
            (event.strategy_id, "strategy_id"),
            (event.data_ingestion_id, "data_ingestion_id"),
            (event.order_id, "order_id"),
            (event.trace_id, "trace_id"),
        ):
            if value is not None:
                _check_id(value, field)
        normalized_time = _utc(event.event_time, "event_time")
        if normalized_time != event.event_time:
            raise ValueError("operational event timestamp is not normalized to UTC")
        safe_payload = _safe_payload(json.loads(event.payload_json))
        if safe_payload != event.payload_json:
            raise ValueError("operational event payload is not canonical")
        if event.previous_event_sha256 != previous:
            raise ValueError("operational event hash chain is broken")
        _check_sha(event.event_sha256, "event_sha256")
        if event.previous_event_sha256 is not None:
            _check_sha(event.previous_event_sha256, "previous_event_sha256")
        if _event_digest(event.payload()) != event.event_sha256:
            raise ValueError("operational event checksum mismatch")
        current_time = datetime.fromisoformat(normalized_time)
        if previous_time is not None and current_time < previous_time:
            raise ValueError("operational event clock moved backward")
        previous = event.event_sha256
        previous_time = current_time


def _row_event(row: sqlite3.Row) -> RunEvent:
    return RunEvent(
        run_id=row["run_id"],
        sequence=row["sequence"],
        event_id=row["event_id"],
        event_time=row["event_time"],
        component=row["component"],
        event_type=row["event_type"],
        severity=row["severity"],
        correlation_id=row["correlation_id"],
        engine_id=row["engine_id"],
        strategy_id=row["strategy_id"],
        data_ingestion_id=row["data_ingestion_id"],
        order_id=row["order_id"],
        trace_id=row["trace_id"],
        payload_json=row["payload_json"],
        previous_event_sha256=row["previous_event_sha256"],
        event_sha256=row["event_sha256"],
    )


class OperationsLedger:
    """Private local SQLite ledger with idempotent writes and append-only chains."""

    def __init__(self, path: str | Path):
        if str(path) == ":memory:":
            raise ValueError("operations ledger requires a filesystem path")
        raw_path = Path(path).expanduser()
        if raw_path.is_symlink():
            raise ValueError("operations ledger path cannot be a symlink")
        self.path = raw_path.absolute()
        if self.path.name in {"", ".", ".."}:
            raise ValueError("operations ledger requires a filesystem path")
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        parent_mode = stat.S_IMODE(self.path.parent.stat().st_mode)
        if parent_mode & 0o077:
            raise PermissionError("operations ledger directory must be private (0700)")
        if not self.path.exists():
            descriptor = os.open(
                self.path,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                0o600,
            )
            os.close(descriptor)
        file_info = self.path.lstat()
        if not stat.S_ISREG(file_info.st_mode) or file_info.st_nlink != 1:
            raise PermissionError("operations ledger must be a single-link regular file")
        file_mode = stat.S_IMODE(file_info.st_mode)
        if file_mode & 0o077:
            raise PermissionError("operations ledger file must be private (0600)")
        with closing(self._connect()) as connection:
            connection.executescript(
                """
                PRAGMA foreign_keys=ON;
                CREATE TABLE IF NOT EXISTS run_receipts (
                    run_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    receipt_sha256 TEXT NOT NULL UNIQUE,
                    stable_run_sha256 TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS run_events (
                    run_id TEXT NOT NULL,
                    sequence INTEGER NOT NULL,
                    event_id TEXT NOT NULL,
                    event_time TEXT NOT NULL,
                    component TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    correlation_id TEXT,
                    engine_id TEXT,
                    strategy_id TEXT,
                    data_ingestion_id TEXT,
                    order_id TEXT,
                    trace_id TEXT,
                    payload_json TEXT NOT NULL,
                    previous_event_sha256 TEXT,
                    event_sha256 TEXT NOT NULL,
                    PRIMARY KEY (run_id, sequence),
                    UNIQUE (run_id, event_id),
                    FOREIGN KEY (run_id) REFERENCES run_receipts(run_id)
                );
                CREATE TRIGGER IF NOT EXISTS run_receipts_no_update
                BEFORE UPDATE ON run_receipts
                BEGIN SELECT RAISE(ABORT, 'run receipts append only'); END;
                CREATE TRIGGER IF NOT EXISTS run_receipts_no_delete
                BEFORE DELETE ON run_receipts
                BEGIN SELECT RAISE(ABORT, 'run receipts append only'); END;
                CREATE TRIGGER IF NOT EXISTS run_events_no_update
                BEFORE UPDATE ON run_events
                BEGIN SELECT RAISE(ABORT, 'run events append only'); END;
                CREATE TRIGGER IF NOT EXISTS run_events_no_delete
                BEFORE DELETE ON run_events
                BEGIN SELECT RAISE(ABORT, 'run events append only'); END;
                """
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=15.0, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def record_run(self, receipt: RunReceipt) -> RunReceipt:
        verify_run_receipt(receipt)
        payload_json = _canonical(receipt.as_dict()).decode("utf-8")
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = connection.execute(
                    "SELECT payload_json, receipt_sha256 FROM run_receipts WHERE run_id = ?",
                    (receipt.run_id,),
                ).fetchone()
                if row is not None:
                    if (
                        row["receipt_sha256"] != receipt.receipt_sha256
                        or row["payload_json"] != payload_json
                    ):
                        raise ValueError("run_id already exists with different or altered receipt")
                    connection.execute("COMMIT")
                    return receipt
                connection.execute(
                    "INSERT INTO run_receipts VALUES (?, ?, ?, ?)",
                    (
                        receipt.run_id,
                        payload_json,
                        receipt.receipt_sha256,
                        receipt.stable_run_sha256,
                    ),
                )
                connection.execute("COMMIT")
                return receipt
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise

    def append_event(
        self,
        *,
        run_id: str,
        event_id: str,
        event_time: str,
        component: str,
        event_type: str,
        severity: str,
        payload: Mapping[str, object],
        correlation_id: str | None = None,
        engine_id: str | None = None,
        strategy_id: str | None = None,
        data_ingestion_id: str | None = None,
        order_id: str | None = None,
        trace_id: str | None = None,
    ) -> RunEvent:
        for value, field in (
            (run_id, "run_id"),
            (event_id, "event_id"),
            (component, "component"),
        ):
            _check_id(value, field)
        normalized_time = _utc(event_time, "event_time")
        if event_type not in _EVENT_TYPES or severity not in _SEVERITIES:
            raise ValueError("unsupported operational event type or severity")
        for value, field in (
            (correlation_id, "correlation_id"),
            (engine_id, "engine_id"),
            (strategy_id, "strategy_id"),
            (data_ingestion_id, "data_ingestion_id"),
            (order_id, "order_id"),
            (trace_id, "trace_id"),
        ):
            if value is not None:
                _check_id(value, field)
        payload_json = _safe_payload(payload)
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                if connection.execute(
                    "SELECT 1 FROM run_receipts WHERE run_id = ?", (run_id,)
                ).fetchone() is None:
                    raise ValueError("operational event requires a recorded run receipt")
                history_rows = connection.execute(
                    "SELECT * FROM run_events WHERE run_id = ? ORDER BY sequence",
                    (run_id,),
                ).fetchall()
                history = [_row_event(row) for row in history_rows]
                _verify_event_chain(history)
                existing = next(
                    (item for item in history if item.event_id == event_id),
                    None,
                )
                if existing is not None:
                    prior = existing
                    if (
                        prior.event_time != normalized_time
                        or prior.component != component
                        or prior.event_type != event_type
                        or prior.severity != severity
                        or prior.payload_json != payload_json
                        or prior.correlation_id != correlation_id
                        or prior.engine_id != engine_id
                        or prior.strategy_id != strategy_id
                        or prior.data_ingestion_id != data_ingestion_id
                        or prior.order_id != order_id
                        or prior.trace_id != trace_id
                    ):
                        raise ValueError("event_id already exists with different content")
                    connection.execute("COMMIT")
                    return prior
                last = history[-1] if history else None
                sequence = 1 if last is None else last.sequence + 1
                previous_hash = None if last is None else last.event_sha256
                if last is not None and datetime.fromisoformat(normalized_time) < datetime.fromisoformat(last.event_time):
                    raise ValueError("operational event clock moved backward")
                provisional = RunEvent(
                    run_id=run_id,
                    sequence=sequence,
                    event_id=event_id,
                    event_time=normalized_time,
                    component=component,
                    event_type=event_type,
                    severity=severity,
                    correlation_id=correlation_id,
                    engine_id=engine_id,
                    strategy_id=strategy_id,
                    data_ingestion_id=data_ingestion_id,
                    order_id=order_id,
                    trace_id=trace_id,
                    payload_json=payload_json,
                    previous_event_sha256=previous_hash,
                    event_sha256="0" * 64,
                )
                event = replace(
                    provisional,
                    event_sha256=_event_digest(provisional.payload()),
                )
                connection.execute(
                    "INSERT INTO run_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        event.run_id,
                        event.sequence,
                        event.event_id,
                        event.event_time,
                        event.component,
                        event.event_type,
                        event.severity,
                        event.correlation_id,
                        event.engine_id,
                        event.strategy_id,
                        event.data_ingestion_id,
                        event.order_id,
                        event.trace_id,
                        event.payload_json,
                        event.previous_event_sha256,
                        event.event_sha256,
                    ),
                )
                connection.execute("COMMIT")
                return event
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise

    def run_receipt(self, run_id: str) -> RunReceipt:
        _check_id(run_id, "run_id")
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT payload_json FROM run_receipts WHERE run_id = ?", (run_id,)
            ).fetchone()
        if row is None:
            raise KeyError(run_id)
        raw = json.loads(row["payload_json"])
        if raw.get("schema") != "rfa/operational-run-receipt/1":
            raise ValueError("stored run receipt schema is invalid")
        receipt = RunReceipt(
            run_id=raw["run_id"],
            source_sha=raw["source_sha"],
            branch=raw["branch"],
            python_version=raw["python_version"],
            dependencies=tuple(tuple(item) for item in raw["dependencies"]),
            fixture_seed=raw["fixture_seed"],
            fixture_sha256=raw["fixture_sha256"],
            source_vintage_receipt_sha256s=tuple(raw["source_vintage_receipt_sha256s"]),
            config_sha256=raw["config_sha256"],
            execution_mode=raw["execution_mode"],
            status=raw["status"],
            started_at=raw["started_at"],
            finished_at=raw["finished_at"],
            stable_run_sha256=raw["stable_run_sha256"],
            receipt_sha256=raw["receipt_sha256"],
        )
        verify_run_receipt(receipt)
        return receipt

    def events(self, run_id: str) -> list[RunEvent]:
        _check_id(run_id, "run_id")
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT * FROM run_events WHERE run_id = ? ORDER BY sequence",
                (run_id,),
            ).fetchall()
        events = [_row_event(row) for row in rows]
        _verify_event_chain(events)
        return events

    def export_run_bundle(self, run_id: str) -> dict:
        receipt = self.run_receipt(run_id)
        events = self.events(run_id)
        payload = {
            "schema": "rfa/operational-run-bundle/1",
            "run_receipt": receipt.as_dict(),
            "events": [event.as_dict() for event in events],
        }
        return {**payload, "bundle_sha256": _sha(payload)}


def verify_run_bundle(bundle: Mapping[str, object]) -> None:
    """Verify the bundle digest, embedded run receipt and event hash chain."""
    if (
        not isinstance(bundle, Mapping)
        or set(bundle) != {"schema", "run_receipt", "events", "bundle_sha256"}
        or bundle.get("schema") != "rfa/operational-run-bundle/1"
    ):
        raise ValueError("invalid operational run bundle")
    claimed = bundle.get("bundle_sha256")
    payload = {key: value for key, value in bundle.items() if key != "bundle_sha256"}
    _check_sha(claimed, "bundle_sha256")
    if _sha(payload) != claimed:
        raise ValueError("operational run bundle checksum mismatch")
    raw_receipt = bundle.get("run_receipt")
    receipt_fields = {
        "schema", "run_id", "source_sha", "branch", "python_version", "dependencies",
        "fixture_seed", "fixture_sha256", "source_vintage_receipt_sha256s",
        "config_sha256", "execution_mode", "status", "started_at", "finished_at",
        "stable_run_sha256", "receipt_sha256",
    }
    if not isinstance(raw_receipt, Mapping):
        raise TypeError("operational run bundle receipt must be a mapping")
    if (
        set(raw_receipt) != receipt_fields
        or raw_receipt.get("schema") != "rfa/operational-run-receipt/1"
    ):
        raise ValueError("operational run bundle receipt schema is invalid")
    receipt = RunReceipt(
        run_id=raw_receipt["run_id"],
        source_sha=raw_receipt["source_sha"],
        branch=raw_receipt["branch"],
        python_version=raw_receipt["python_version"],
        dependencies=tuple(tuple(item) for item in raw_receipt["dependencies"]),
        fixture_seed=raw_receipt["fixture_seed"],
        fixture_sha256=raw_receipt["fixture_sha256"],
        source_vintage_receipt_sha256s=tuple(raw_receipt["source_vintage_receipt_sha256s"]),
        config_sha256=raw_receipt["config_sha256"],
        execution_mode=raw_receipt["execution_mode"],
        status=raw_receipt["status"],
        started_at=raw_receipt["started_at"],
        finished_at=raw_receipt["finished_at"],
        stable_run_sha256=raw_receipt["stable_run_sha256"],
        receipt_sha256=raw_receipt["receipt_sha256"],
    )
    verify_run_receipt(receipt)
    raw_events = bundle.get("events")
    if not isinstance(raw_events, list):
        raise TypeError("operational run bundle events must be a list")
    events = []
    for raw in raw_events:
        event_fields = {
            "schema", "run_id", "sequence", "event_id", "event_time", "component",
            "event_type", "severity", "correlation_id", "engine_id", "strategy_id",
            "data_ingestion_id", "order_id", "trace_id", "payload",
            "previous_event_sha256", "event_sha256",
        }
        if not isinstance(raw, Mapping):
            raise TypeError("operational run bundle event must be a mapping")
        if set(raw) != event_fields or raw.get("schema") != "rfa/operational-event/1":
            raise ValueError("operational run bundle event schema is invalid")
        safe_payload = _safe_payload(raw["payload"])
        events.append(
            RunEvent(
                run_id=raw["run_id"],
                sequence=raw["sequence"],
                event_id=raw["event_id"],
                event_time=raw["event_time"],
                component=raw["component"],
                event_type=raw["event_type"],
                severity=raw["severity"],
                correlation_id=raw["correlation_id"],
                engine_id=raw["engine_id"],
                strategy_id=raw["strategy_id"],
                data_ingestion_id=raw["data_ingestion_id"],
                order_id=raw["order_id"],
                trace_id=raw["trace_id"],
                payload_json=safe_payload,
                previous_event_sha256=raw["previous_event_sha256"],
                event_sha256=raw["event_sha256"],
            )
        )
    if any(event.run_id != receipt.run_id for event in events):
        raise ValueError("operational run bundle mixes run identities")
    _verify_event_chain(events)


@dataclass(frozen=True, slots=True)
class OperationalAlert:
    code: str
    severity: str
    metric: str
    observed: float | bool
    threshold: float | bool
    operator_action: str

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "severity": self.severity,
            "metric": self.metric,
            "observed": self.observed,
            "threshold": self.threshold,
            "operator_action": self.operator_action,
        }


def evaluate_operational_alerts(
    metrics: Mapping[str, int | float | bool],
) -> list[OperationalAlert]:
    """Evaluate deterministic safety/operations thresholds; no remote alerts sent."""
    if not isinstance(metrics, Mapping):
        raise TypeError("operational metrics must be a mapping")
    if any(not isinstance(name, str) for name in metrics):
        raise TypeError("operational metric names must be strings")
    unknown = set(metrics) - _METRIC_FIELDS
    if unknown:
        raise ValueError(f"unknown operational metrics: {sorted(unknown)}")
    for name, value in metrics.items():
        if name.endswith("_healthy"):
            if type(value) is not bool:
                raise TypeError(f"{name} must be boolean")
        elif type(value) not in (int, float) or not math.isfinite(float(value)) or value < 0:
            raise ValueError(f"{name} must be a finite nonnegative number")
    rules = (
        ("stale_market_data", "data_age_ms", 120_000.0, "CRITICAL", "Pause affected strategies and quarantine stale observations"),
        ("clock_drift", "clock_drift_ms", 1_000.0, "HIGH", "Stop event-time-sensitive calculations until clocks are reconciled"),
        ("queue_backlog", "queue_depth", 1_000.0, "HIGH", "Throttle ingestion and inspect consumer lag"),
        ("retry_storm", "retry_count", 10.0, "HIGH", "Open provider circuit breaker and apply bounded backoff"),
        ("provider_error_rate", "error_rate", 0.05, "HIGH", "Degrade provider readiness and investigate upstream errors"),
        ("stuck_orders", "stuck_orders", 0.0, "CRITICAL", "Halt new order release and reconcile outstanding orders"),
        ("reconciliation_mismatch", "reconciliation_mismatch_count", 0.0, "CRITICAL", "Keep execution disabled until cash and positions reconcile"),
        ("risk_limit_breach", "risk_limit_breach_count", 0.0, "CRITICAL", "Keep execution disabled and escalate the risk breach"),
        ("engine_unhealthy", "engine_healthy", True, "CRITICAL", "Stop the engine and run recovery diagnostics"),
        ("provider_unhealthy", "provider_healthy", True, "HIGH", "Quarantine the provider and prevent silent source substitution"),
    )
    alerts = []
    for code, metric, threshold, severity, action in rules:
        if metric not in metrics:
            continue
        observed = metrics[metric]
        breached = observed is False if threshold is True else (
            observed > threshold if threshold != 0.0 else observed > 0
        )
        if breached:
            alerts.append(
                OperationalAlert(
                    code=code,
                    severity=severity,
                    metric=metric,
                    observed=observed,
                    threshold=threshold,
                    operator_action=action,
                )
            )
    return alerts
