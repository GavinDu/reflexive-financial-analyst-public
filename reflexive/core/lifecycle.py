"""Deterministic, fail-closed application engine lifecycle orchestration.

This contract deliberately does not normalize engine execution semantics. Each
adapter declares its own capabilities and owns its engine-specific behavior.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from threading import RLock
from typing import Any, Protocol


_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")


class EngineState(StrEnum):
    UNINITIALIZED = "UNINITIALIZED"
    CONFIGURED = "CONFIGURED"
    VALIDATING = "VALIDATING"
    INITIALIZED = "INITIALIZED"
    READY = "READY"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"
    FAILED = "FAILED"
    RECOVERING = "RECOVERING"


class LifecycleError(RuntimeError):
    """Base exception for lifecycle contract violations."""


class InvalidTransitionError(LifecycleError):
    """Raised when a requested state transition is not permitted."""


class CapabilityError(LifecycleError):
    """Raised when an adapter cannot satisfy an explicit capability request."""


Cleanup = Callable[[], None]
RegisterCleanup = Callable[[str, Cleanup], None]


class EngineAdapter(Protocol):
    """Synchronous adapter contract; implementations retain native semantics."""

    capabilities: Iterable[str]

    def validate(self, config: Mapping[str, Any]) -> None: ...

    def reset(self) -> None: ...

    def initialize(
        self,
        config: Mapping[str, Any],
        register_cleanup: RegisterCleanup,
        *,
        timeout_seconds: float,
    ) -> None: ...

    def start(self, *, timeout_seconds: float) -> None: ...

    def pause(self, *, timeout_seconds: float) -> None: ...

    def resume(self, *, timeout_seconds: float) -> None: ...

    def stop(self, *, timeout_seconds: float) -> None: ...

    def recover(
        self,
        config: Mapping[str, Any],
        register_cleanup: RegisterCleanup,
        *,
        timeout_seconds: float,
    ) -> bool: ...


@dataclass(frozen=True, slots=True)
class LifecycleEvent:
    sequence: int
    engine_id: str
    previous_state: EngineState
    current_state: EngineState
    occurred_at: datetime
    reason_code: str

    def to_operations_event(
        self, *, run_id: str, event_id: str | None = None
    ) -> dict[str, Any]:
        """Return append_event kwargs compatible with issue #23's ledger schema."""
        if not isinstance(run_id, str) or not _SAFE_ID.fullmatch(run_id):
            raise ValueError("run_id must be a bounded non-sensitive identifier")
        event_identity = (
            f"{run_id}:{self.engine_id}:{self.sequence}".encode()
        )
        selected_event_id = event_id or (
            "engine-lifecycle-" + hashlib.sha256(event_identity).hexdigest()[:32]
        )
        if not isinstance(selected_event_id, str) or not _SAFE_ID.fullmatch(
            selected_event_id
        ):
            raise ValueError("event_id must be a bounded non-sensitive identifier")
        return {
            "run_id": run_id,
            "event_id": selected_event_id,
            "event_time": self.occurred_at.isoformat(),
            "component": "engine-lifecycle",
            "event_type": "engine.lifecycle",
            "severity": (
                "ERROR"
                if self.current_state is EngineState.FAILED
                else "INFO"
            ),
            "correlation_id": run_id,
            "engine_id": self.engine_id,
            "payload": {
                "status": self.current_state.value,
                "reason_code": self.reason_code,
                "engine_state": self.current_state.value,
            },
        }


_TRANSITIONS: dict[EngineState, frozenset[EngineState]] = {
    EngineState.UNINITIALIZED: frozenset({EngineState.CONFIGURED, EngineState.FAILED}),
    EngineState.CONFIGURED: frozenset(
        {EngineState.VALIDATING, EngineState.STOPPING, EngineState.FAILED}
    ),
    EngineState.VALIDATING: frozenset(
        {EngineState.INITIALIZED, EngineState.FAILED, EngineState.STOPPING}
    ),
    EngineState.INITIALIZED: frozenset(
        {EngineState.READY, EngineState.FAILED, EngineState.STOPPING}
    ),
    EngineState.READY: frozenset(
        {EngineState.RUNNING, EngineState.FAILED, EngineState.STOPPING}
    ),
    EngineState.RUNNING: frozenset(
        {EngineState.PAUSED, EngineState.FAILED, EngineState.STOPPING}
    ),
    EngineState.PAUSED: frozenset(
        {EngineState.RUNNING, EngineState.FAILED, EngineState.STOPPING}
    ),
    EngineState.STOPPING: frozenset({EngineState.STOPPED, EngineState.FAILED}),
    EngineState.STOPPED: frozenset({EngineState.CONFIGURED, EngineState.FAILED}),
    EngineState.FAILED: frozenset(
        {EngineState.RECOVERING, EngineState.CONFIGURED, EngineState.STOPPING}
    ),
    EngineState.RECOVERING: frozenset(
        {EngineState.INITIALIZED, EngineState.FAILED, EngineState.STOPPING}
    ),
}


class EngineLifecycle:
    """Serialize lifecycle operations and own registered resources.

    Resource cleanup is LIFO. Adapters register each resource immediately
    after acquisition so partial initialization can be rolled back safely.
    """

    def __init__(
        self,
        engine_id: str,
        adapter: EngineAdapter,
        *,
        required_capabilities: Iterable[str] = (),
        max_recovery_attempts: int = 1,
        operation_timeout_seconds: float = 30.0,
        shutdown_timeout_seconds: float = 15.0,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if not isinstance(engine_id, str) or not _SAFE_ID.fullmatch(engine_id):
            raise ValueError("engine_id must be a bounded non-sensitive identifier")
        if type(max_recovery_attempts) is not int or max_recovery_attempts < 0:
            raise ValueError("max_recovery_attempts must be a non-negative integer")
        if (
            type(operation_timeout_seconds) not in (int, float)
            or not math.isfinite(operation_timeout_seconds)
            or operation_timeout_seconds <= 0
        ):
            raise ValueError("operation_timeout_seconds must be finite and positive")
        if (
            type(shutdown_timeout_seconds) not in (int, float)
            or not math.isfinite(shutdown_timeout_seconds)
            or shutdown_timeout_seconds <= 0
        ):
            raise ValueError("shutdown_timeout_seconds must be finite and positive")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self.engine_id = engine_id.strip()
        self.adapter = adapter
        self.required_capabilities = frozenset(required_capabilities)
        if any(
            not isinstance(item, str) or not item.strip()
            for item in self.required_capabilities
        ):
            raise ValueError("required capabilities must be non-empty strings")
        self.max_recovery_attempts = max_recovery_attempts
        self.operation_timeout_seconds = float(operation_timeout_seconds)
        self.shutdown_timeout_seconds = float(shutdown_timeout_seconds)
        self._clock = clock
        self._state = EngineState.UNINITIALIZED
        self._config: dict[str, Any] = {}
        self._resources: list[tuple[str, Cleanup]] = []
        self._resource_names: set[str] = set()
        self._recovery_attempts = 0
        self._events: list[LifecycleEvent] = []
        self._lock = RLock()

    @property
    def state(self) -> EngineState:
        with self._lock:
            return self._state

    @property
    def events(self) -> tuple[LifecycleEvent, ...]:
        with self._lock:
            return tuple(self._events)

    @property
    def active_resources(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(name for name, _ in self._resources)

    @property
    def recovery_attempts(self) -> int:
        with self._lock:
            return self._recovery_attempts

    def _transition(self, target: EngineState, reason_code: str) -> None:
        previous = self._state
        if target not in _TRANSITIONS[previous]:
            raise InvalidTransitionError(
                "invalid engine lifecycle transition: "
                f"{previous.value} -> {target.value}"
            )
        if not isinstance(reason_code, str) or not _SAFE_ID.fullmatch(reason_code):
            raise ValueError("lifecycle reason_code must be a bounded reason code")
        occurred_at = self._clock()
        if occurred_at.tzinfo is None or occurred_at.utcoffset() is None:
            raise ValueError("lifecycle clock must return a timezone-aware datetime")
        self._state = target
        self._events.append(
            LifecycleEvent(
                sequence=len(self._events) + 1,
                engine_id=self.engine_id,
                previous_state=previous,
                current_state=target,
                occurred_at=occurred_at.astimezone(UTC),
                reason_code=reason_code,
            )
        )

    def configure(self, config: Mapping[str, Any]) -> None:
        if not isinstance(config, Mapping):
            raise TypeError("engine configuration must be a mapping")
        with self._lock:
            if self._state not in {
                EngineState.UNINITIALIZED,
                EngineState.STOPPED,
                EngineState.FAILED,
            }:
                raise InvalidTransitionError(
                    f"cannot configure an engine from {self._state.value}"
                )
            if self._state in {EngineState.STOPPED, EngineState.FAILED}:
                reset = getattr(self.adapter, "reset", None)
                if not callable(reset):
                    raise LifecycleError(
                        "stopped or failed adapter must implement explicit reset"
                    )
                reset()
            self._config = dict(config)
            self._resources.clear()
            self._resource_names.clear()
            self._recovery_attempts = 0
            self._transition(EngineState.CONFIGURED, "configuration-accepted")

    def register_cleanup(self, resource_name: str, cleanup: Cleanup) -> None:
        with self._lock:
            if self._state not in {
                EngineState.VALIDATING,
                EngineState.RECOVERING,
                EngineState.INITIALIZED,
                EngineState.READY,
                EngineState.RUNNING,
                EngineState.PAUSED,
            }:
                raise LifecycleError(
                    f"cannot register a resource while engine is {self._state.value}"
                )
            if not isinstance(resource_name, str) or not resource_name.strip():
                raise ValueError("resource_name must be a non-empty string")
            if not callable(cleanup):
                raise TypeError("resource cleanup must be callable")
            name = resource_name.strip()
            if name in self._resource_names:
                raise LifecycleError(f"duplicate active engine resource: {name}")
            self._resources.append((name, cleanup))
            self._resource_names.add(name)

    def _cleanup_resources(self) -> list[Exception]:
        errors: list[Exception] = []
        while self._resources:
            name, cleanup = self._resources.pop()
            self._resource_names.discard(name)
            try:
                cleanup()
            # Adapter and cleanup failures must be caught so remaining resources still close.
            except Exception as exc:  # noqa: BLE001
                errors.append(
                    LifecycleError(
                        f"resource cleanup failed: {name}: {type(exc).__name__}"
                    )
                )
        return errors

    def _fail(self, reason_code: str) -> list[Exception]:
        errors = self._cleanup_resources()
        if self._state is not EngineState.FAILED:
            self._transition(EngineState.FAILED, reason_code)
        return errors

    def _capabilities(self) -> frozenset[str]:
        raw = getattr(self.adapter, "capabilities", ())
        if callable(raw):
            raw = raw()
        try:
            capabilities = frozenset(raw)
        except TypeError as exc:
            raise CapabilityError(
                "adapter capabilities must be an iterable of strings"
            ) from exc
        if any(not isinstance(item, str) or not item.strip() for item in capabilities):
            raise CapabilityError("adapter capabilities must contain non-empty strings")
        return capabilities

    def _validate_capabilities(self) -> None:
        available = self._capabilities()
        missing = self.required_capabilities - available
        if missing:
            raise CapabilityError(
                "engine adapter lacks required capabilities: "
                + ", ".join(sorted(missing))
            )

    def initialize(self) -> None:
        with self._lock:
            if self._state in {
                EngineState.INITIALIZED,
                EngineState.READY,
                EngineState.RUNNING,
                EngineState.PAUSED,
            }:
                return
            if self._state is not EngineState.CONFIGURED:
                raise InvalidTransitionError(
                    f"cannot initialize an engine from {self._state.value}"
                )
            self._transition(EngineState.VALIDATING, "initialization-started")
            try:
                self._validate_capabilities()
                validate = getattr(self.adapter, "validate", None)
                if callable(validate):
                    validate(dict(self._config))
                self.adapter.initialize(
                    dict(self._config),
                    self.register_cleanup,
                    timeout_seconds=self.operation_timeout_seconds,
                )
                readiness = getattr(self.adapter, "is_ready", None)
                if callable(readiness) and readiness() is not True:
                    raise LifecycleError("adapter readiness check did not pass")
                self._transition(EngineState.INITIALIZED, "initialization-completed")
                self._transition(EngineState.READY, "readiness-confirmed")
            except Exception as exc:
                cleanup_errors = self._fail("initialization-failed")
                detail = f"engine initialization failed: {type(exc).__name__}"
                if cleanup_errors:
                    detail += f"; {len(cleanup_errors)} resource cleanup error(s)"
                raise LifecycleError(detail) from exc

    def start(self) -> None:
        with self._lock:
            if self._state is EngineState.RUNNING:
                return
            if self._state is not EngineState.READY:
                raise InvalidTransitionError(
                    f"cannot start an engine from {self._state.value}"
                )
            try:
                self.adapter.start(timeout_seconds=self.operation_timeout_seconds)
                self._transition(EngineState.RUNNING, "engine-started")
            except Exception as exc:
                cleanup_errors = self._fail("start-failed")
                detail = f"engine start failed: {type(exc).__name__}"
                if cleanup_errors:
                    detail += f"; {len(cleanup_errors)} resource cleanup error(s)"
                raise LifecycleError(detail) from exc

    def pause(self) -> None:
        with self._lock:
            if self._state is EngineState.PAUSED:
                return
            if self._state is not EngineState.RUNNING:
                raise InvalidTransitionError(
                    f"cannot pause an engine from {self._state.value}"
                )
            pause = getattr(self.adapter, "pause", None)
            if not callable(pause):
                raise CapabilityError("engine adapter does not implement pause")
            try:
                pause(timeout_seconds=self.operation_timeout_seconds)
                self._transition(EngineState.PAUSED, "engine-paused")
            except Exception as exc:
                cleanup_errors = self._fail("pause-failed")
                detail = f"engine pause failed: {type(exc).__name__}"
                if cleanup_errors:
                    detail += f"; {len(cleanup_errors)} resource cleanup error(s)"
                raise LifecycleError(detail) from exc

    def resume(self) -> None:
        with self._lock:
            if self._state is EngineState.RUNNING:
                return
            if self._state is not EngineState.PAUSED:
                raise InvalidTransitionError(
                    f"cannot resume an engine from {self._state.value}"
                )
            resume = getattr(self.adapter, "resume", None)
            if not callable(resume):
                raise CapabilityError("engine adapter does not implement resume")
            try:
                resume(timeout_seconds=self.operation_timeout_seconds)
                self._transition(EngineState.RUNNING, "engine-resumed")
            except Exception as exc:
                cleanup_errors = self._fail("resume-failed")
                detail = f"engine resume failed: {type(exc).__name__}"
                if cleanup_errors:
                    detail += f"; {len(cleanup_errors)} resource cleanup error(s)"
                raise LifecycleError(detail) from exc

    def recover(self) -> None:
        with self._lock:
            if self._state is not EngineState.FAILED:
                raise InvalidTransitionError(
                    f"cannot recover an engine from {self._state.value}"
                )
            if self._recovery_attempts >= self.max_recovery_attempts:
                raise LifecycleError("engine recovery attempt limit reached")
            recover = getattr(self.adapter, "recover", None)
            if not callable(recover):
                raise CapabilityError("engine adapter does not implement recovery")
            self._recovery_attempts += 1
            self._transition(EngineState.RECOVERING, "recovery-started")
            try:
                self._validate_capabilities()
                recovered = recover(
                    dict(self._config),
                    self.register_cleanup,
                    timeout_seconds=self.operation_timeout_seconds,
                )
                if recovered is not True:
                    raise LifecycleError("adapter did not confirm successful recovery")
                readiness = getattr(self.adapter, "is_ready", None)
                if callable(readiness) and readiness() is not True:
                    raise LifecycleError(
                        "adapter readiness check did not pass after recovery"
                    )
                self._transition(EngineState.INITIALIZED, "recovery-completed")
                self._transition(EngineState.READY, "readiness-confirmed")
            except Exception as exc:
                cleanup_errors = self._fail("recovery-failed")
                detail = f"engine recovery failed: {type(exc).__name__}"
                if cleanup_errors:
                    detail += f"; {len(cleanup_errors)} resource cleanup error(s)"
                raise LifecycleError(detail) from exc

    def health(self) -> bool:
        """Return adapter health only while the lifecycle is in an operational state."""
        with self._lock:
            if self._state not in {
                EngineState.READY,
                EngineState.RUNNING,
                EngineState.PAUSED,
            }:
                return False
            health_check = getattr(self.adapter, "health", None)
            if not callable(health_check):
                return True
            return health_check() is True

    def stop(self) -> None:
        with self._lock:
            if self._state is EngineState.STOPPED:
                return
            if self._state is EngineState.UNINITIALIZED:
                return
            if self._state is EngineState.STOPPING:
                return
            self._transition(EngineState.STOPPING, "shutdown-started")
            errors: list[Exception] = []
            stop = getattr(self.adapter, "stop", None)
            if callable(stop):
                try:
                    stop(timeout_seconds=self.shutdown_timeout_seconds)
                # Continue cleanup even when adapter hooks raise arbitrary exceptions.
                except Exception as exc:  # noqa: BLE001
                    errors.append(
                        LifecycleError(f"adapter stop failed: {type(exc).__name__}")
                    )
            errors.extend(self._cleanup_resources())
            close = getattr(self.adapter, "close", None)
            if callable(close):
                try:
                    close()
                # Always attempt final close after stop and resource cleanup.
                except Exception as exc:  # noqa: BLE001
                    errors.append(
                        LifecycleError(f"adapter close failed: {type(exc).__name__}")
                    )
            if errors:
                self._transition(EngineState.FAILED, "shutdown-failed")
                raise LifecycleError(
                    f"engine shutdown completed with {len(errors)} cleanup error(s)"
                ) from errors[0]
            self._transition(EngineState.STOPPED, "shutdown-completed")


AdapterFactory = Callable[[], EngineAdapter]


class EngineOrchestrator:
    """Explicit adapter registry with no silent engine fallback."""

    def __init__(self) -> None:
        self._adapters: dict[str, tuple[frozenset[str], AdapterFactory]] = {}
        self._lock = RLock()

    def register_adapter(
        self,
        name: str,
        factory: AdapterFactory,
        *,
        capabilities: Iterable[str],
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("adapter name must be a non-empty string")
        if not callable(factory):
            raise TypeError("adapter factory must be callable")
        declared = frozenset(capabilities)
        if any(not isinstance(item, str) or not item.strip() for item in declared):
            raise ValueError("adapter capabilities must be non-empty strings")
        with self._lock:
            key = name.strip()
            if key in self._adapters:
                raise LifecycleError(f"engine adapter is already registered: {key}")
            self._adapters[key] = (declared, factory)

    def create(
        self,
        engine_id: str,
        config: Mapping[str, Any],
        *,
        required_capabilities: Iterable[str] = (),
        adapter_name: str | None = None,
        max_recovery_attempts: int = 1,
        operation_timeout_seconds: float = 30.0,
        shutdown_timeout_seconds: float = 15.0,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> EngineLifecycle:
        required = frozenset(required_capabilities)
        with self._lock:
            if adapter_name is not None:
                registered = self._adapters.get(adapter_name)
                if registered is None:
                    raise CapabilityError(
                        "requested engine adapter is not registered: "
                        f"{adapter_name}"
                    )
                candidates = [(adapter_name, *registered)]
            else:
                candidates = [
                    (name, declared, factory)
                    for name, (declared, factory) in self._adapters.items()
                    if required <= declared
                ]
            if not candidates:
                raise CapabilityError(
                    "no registered engine adapter satisfies required capabilities"
                )
            if len(candidates) != 1:
                raise CapabilityError(
                    "engine adapter selection is ambiguous; "
                    "specify adapter_name explicitly"
                )
            selected_name, declared, factory = candidates[0]
            missing = required - declared
            if missing:
                raise CapabilityError(
                    f"adapter {selected_name} lacks required capabilities: "
                    + ", ".join(sorted(missing))
                )
            adapter = factory()
            actual = getattr(adapter, "capabilities", ())
            if callable(actual):
                actual = actual()
            actual_capabilities = frozenset(actual)
            if actual_capabilities != declared:
                raise CapabilityError(
                    f"adapter {selected_name} runtime capabilities "
                    "differ from registration"
                )
            lifecycle = EngineLifecycle(
                engine_id,
                adapter,
                required_capabilities=required,
                max_recovery_attempts=max_recovery_attempts,
                operation_timeout_seconds=operation_timeout_seconds,
                shutdown_timeout_seconds=shutdown_timeout_seconds,
                clock=clock,
            )
            lifecycle.configure(config)
            return lifecycle

