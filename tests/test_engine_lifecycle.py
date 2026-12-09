"""Deterministic application engine lifecycle contract tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import pytest

from reflexive.core.lifecycle import (
    CapabilityError,
    EngineLifecycle,
    EngineOrchestrator,
    EngineState,
    InvalidTransitionError,
    LifecycleError,
)
from rfa.operations.observability import (
    OperationsLedger,
    make_run_receipt,
    verify_run_bundle,
)


class FakeAdapter:
    capabilities = frozenset({"clock:deterministic", "execution:paper"})

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.cleanup: list[str] = []
        self.fail_initialize = False
        self.fail_start = False
        self.fail_stop = False

    def validate(self, config):
        self.calls.append("validate")

    def reset(self):
        self.calls.append("reset")
        self.fail_initialize = False
        self.fail_start = False
        self.fail_stop = False

    def initialize(self, config, register_cleanup, *, timeout_seconds):
        self.calls.append("initialize")
        register_cleanup("clock", lambda: self.cleanup.append("clock"))
        register_cleanup("feed", lambda: self.cleanup.append("feed"))
        if self.fail_initialize:
            raise RuntimeError("injected partial initialization failure")

    def is_ready(self):
        return True

    def health(self):
        return True

    def start(self, *, timeout_seconds):
        self.calls.append("start")
        if self.fail_start:
            raise RuntimeError("injected start failure")

    def pause(self, *, timeout_seconds):
        self.calls.append("pause")

    def resume(self, *, timeout_seconds):
        self.calls.append("resume")

    def stop(self, *, timeout_seconds):
        self.calls.append("stop")
        if self.fail_stop:
            raise TimeoutError("injected graceful-stop timeout")

    def close(self):
        self.calls.append("close")

    def recover(self, config, register_cleanup, *, timeout_seconds):
        self.calls.append("recover")
        register_cleanup(
            "recovered-clock", lambda: self.cleanup.append("recovered-clock")
        )
        return True


def make_lifecycle(adapter=None, **kwargs):
    required_capabilities = kwargs.pop(
        "required_capabilities", {"clock:deterministic"}
    )
    lifecycle = EngineLifecycle(
        "research-engine",
        adapter or FakeAdapter(),
        required_capabilities=required_capabilities,
        clock=lambda: datetime(2026, 12, 8, tzinfo=UTC),
        **kwargs,
    )
    lifecycle.configure({"mode": "OFFLINE_SIMULATION"})
    return lifecycle


def test_lifecycle_happy_path_is_idempotent_and_ordered():
    adapter = FakeAdapter()
    lifecycle = make_lifecycle(adapter)

    lifecycle.initialize()
    lifecycle.initialize()
    assert lifecycle.state is EngineState.READY

    lifecycle.start()
    lifecycle.start()
    assert lifecycle.state is EngineState.RUNNING

    lifecycle.pause()
    lifecycle.pause()
    assert lifecycle.state is EngineState.PAUSED

    lifecycle.resume()
    lifecycle.resume()
    assert lifecycle.state is EngineState.RUNNING

    lifecycle.stop()
    lifecycle.stop()
    assert lifecycle.state is EngineState.STOPPED
    assert adapter.cleanup == ["feed", "clock"]
    assert adapter.calls.count("initialize") == 1
    assert adapter.calls.count("start") == 1
    assert adapter.calls.count("pause") == 1
    assert adapter.calls.count("resume") == 1
    assert adapter.calls.count("stop") == 1
    assert adapter.calls.count("close") == 1
    assert [event.sequence for event in lifecycle.events] == list(
        range(1, len(lifecycle.events) + 1)
    )


def test_invalid_transition_does_not_mutate_state_or_events():
    lifecycle = make_lifecycle()
    before = lifecycle.events

    with pytest.raises(InvalidTransitionError):
        lifecycle.start()

    assert lifecycle.state is EngineState.CONFIGURED
    assert lifecycle.events == before


def test_missing_capability_fails_closed_before_initialization():
    adapter = FakeAdapter()
    lifecycle = make_lifecycle(adapter, required_capabilities={"execution:live"})

    with pytest.raises(LifecycleError):
        lifecycle.initialize()

    assert lifecycle.state is EngineState.FAILED
    assert "initialize" not in adapter.calls


def test_partial_initialization_failure_cleans_up_in_reverse_order():
    adapter = FakeAdapter()
    adapter.fail_initialize = True
    lifecycle = make_lifecycle(adapter)

    with pytest.raises(LifecycleError):
        lifecycle.initialize()

    assert lifecycle.state is EngineState.FAILED
    assert adapter.cleanup == ["feed", "clock"]
    assert lifecycle.active_resources == ()


def test_start_failure_is_terminal_until_explicit_recovery():
    adapter = FakeAdapter()
    adapter.fail_start = True
    lifecycle = make_lifecycle(adapter)
    lifecycle.initialize()

    with pytest.raises(LifecycleError):
        lifecycle.start()

    assert lifecycle.state is EngineState.FAILED
    with pytest.raises(InvalidTransitionError):
        lifecycle.start()

    lifecycle.configure({"mode": "OFFLINE_SIMULATION"})
    lifecycle.initialize()
    assert lifecycle.state is EngineState.READY


def test_recovery_is_bounded_and_requires_explicit_adapter_confirmation():
    adapter = FakeAdapter()
    adapter.fail_start = True
    lifecycle = make_lifecycle(adapter, max_recovery_attempts=1)
    lifecycle.initialize()

    with pytest.raises(LifecycleError):
        lifecycle.start()

    adapter.fail_start = False
    lifecycle.recover()
    assert lifecycle.state is EngineState.READY
    assert lifecycle.recovery_attempts == 1

    with pytest.raises(InvalidTransitionError):
        lifecycle.recover()


def test_concurrent_start_calls_allocate_one_active_engine():
    adapter = FakeAdapter()
    lifecycle = make_lifecycle(adapter)
    lifecycle.initialize()

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: lifecycle.start(), range(32)))

    assert lifecycle.state is EngineState.RUNNING
    assert adapter.calls.count("start") == 1


def test_cleanup_failure_does_not_prevent_remaining_resources_from_closing():
    class CleanupFailureAdapter(FakeAdapter):
        def initialize(self, config, register_cleanup, *, timeout_seconds):
            register_cleanup("first", lambda: self.cleanup.append("first"))
            def fail_cleanup():
                self.cleanup.append("second")
                raise RuntimeError("cleanup failed")
            register_cleanup("second", fail_cleanup)

    adapter = CleanupFailureAdapter()
    lifecycle = make_lifecycle(adapter)
    lifecycle.initialize()

    with pytest.raises(LifecycleError):
        lifecycle.stop()

    assert adapter.cleanup == ["second", "first"]
    assert lifecycle.state is EngineState.FAILED


def test_orchestrator_selects_only_a_unique_capability_match():
    orchestrator = EngineOrchestrator()
    orchestrator.register_adapter(
        "paper-native",
        FakeAdapter,
        capabilities=FakeAdapter.capabilities,
    )
    lifecycle = orchestrator.create(
        "paper-1",
        {"mode": "PAPER"},
        required_capabilities={"execution:paper"},
    )

    assert lifecycle.state is EngineState.CONFIGURED
    lifecycle.initialize()
    assert lifecycle.health() is True


def test_orchestrator_rejects_ambiguous_or_unavailable_adapter_selection():
    orchestrator = EngineOrchestrator()
    orchestrator.register_adapter(
        "vectorbt",
        FakeAdapter,
        capabilities=FakeAdapter.capabilities,
    )
    orchestrator.register_adapter(
        "nautilus",
        FakeAdapter,
        capabilities=FakeAdapter.capabilities,
    )

    with pytest.raises(CapabilityError, match="ambiguous"):
        orchestrator.create(
            "research",
            {"mode": "OFFLINE_SIMULATION"},
            required_capabilities={"clock:deterministic"},
        )
    with pytest.raises(CapabilityError, match="not registered"):
        orchestrator.create(
            "research",
            {"mode": "OFFLINE_SIMULATION"},
            adapter_name="unknown",
        )


def test_readiness_failure_rolls_back_resources_and_health_is_fail_closed():
    class NotReadyAdapter(FakeAdapter):
        def is_ready(self):
            return False

    adapter = NotReadyAdapter()
    lifecycle = make_lifecycle(adapter)

    with pytest.raises(LifecycleError, match="initialization failed"):
        lifecycle.initialize()

    assert lifecycle.state is EngineState.FAILED
    assert adapter.cleanup == ["feed", "clock"]
    assert lifecycle.health() is False


def test_lifecycle_events_append_to_issue23_operational_ledger(tmp_path):
    operations_dir = tmp_path / "operations"
    operations_dir.mkdir(mode=0o700)
    ledger = OperationsLedger(operations_dir / "audit.sqlite3")
    receipt = make_run_receipt(
        run_id="run-lifecycle",
        source_sha="a" * 40,
        branch="main",
        python_version="3.13.18",
        dependencies={"numpy": "2.5.5"},
        fixture_seed=20261208,
        fixture_sha256="b" * 64,
        config_sha256="c" * 64,
        execution_mode="OFFLINE_SIMULATION",
        status="SUCCEEDED",
        started_at="2026-12-08T00:00:00Z",
        finished_at="2026-12-08T00:01:00Z",
    )
    ledger.record_run(receipt)

    lifecycle = make_lifecycle()
    lifecycle.initialize()
    for event in lifecycle.events:
        ledger.append_event(**event.to_operations_event(run_id=receipt.run_id))

    bundle = ledger.export_run_bundle(receipt.run_id)
    verify_run_bundle(bundle)
    assert len(bundle["events"]) == len(lifecycle.events)
    assert all(
        event["event_type"] == "engine.lifecycle" for event in bundle["events"]
    )


def test_graceful_stop_timeout_is_observable_and_resources_still_cleanup():
    adapter = FakeAdapter()
    adapter.fail_stop = True
    lifecycle = make_lifecycle(adapter)
    lifecycle.initialize()
    lifecycle.start()

    with pytest.raises(LifecycleError, match="shutdown completed"):
        lifecycle.stop()

    assert lifecycle.state is EngineState.FAILED
    assert adapter.cleanup == ["feed", "clock"]
    assert lifecycle.active_resources == ()


def test_lifecycle_operation_timeouts_must_be_finite_and_positive():
    with pytest.raises(ValueError, match="operation_timeout_seconds"):
        EngineLifecycle(
            "bad-timeout",
            FakeAdapter(),
            operation_timeout_seconds=0,
        )
    with pytest.raises(ValueError, match="shutdown_timeout_seconds"):
        EngineLifecycle(
            "bad-timeout",
            FakeAdapter(),
            shutdown_timeout_seconds=float("nan"),
        )


def test_reinitialization_requires_explicit_adapter_reset_and_releases_old_resources():
    adapter = FakeAdapter()
    lifecycle = make_lifecycle(adapter)
    lifecycle.initialize()
    lifecycle.start()
    lifecycle.stop()

    lifecycle.configure({"mode": "OFFLINE_SIMULATION", "cycle": 2})
    lifecycle.initialize()
    lifecycle.start()
    lifecycle.stop()

    assert adapter.calls.count("reset") == 1
    assert adapter.cleanup == ["feed", "clock", "feed", "clock"]
    assert lifecycle.state is EngineState.STOPPED


def test_lifecycle_event_ids_are_scoped_to_run_identity():
    lifecycle = make_lifecycle()
    lifecycle.initialize()
    event = lifecycle.events[0]

    first = event.to_operations_event(run_id="run-one")
    second = event.to_operations_event(run_id="run-two")

    assert first["event_id"] != second["event_id"]
