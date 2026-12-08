"""Deterministic application engine lifecycle contract tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest

from reflexive.core.lifecycle import (
    CapabilityError,
    EngineLifecycle,
    EngineState,
    InvalidTransitionError,
    LifecycleError,
)


class FakeAdapter:
    capabilities = frozenset({"clock:deterministic", "execution:paper"})

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.cleanup: list[str] = []
        self.fail_initialize = False
        self.fail_start = False

    def validate(self, config):
        self.calls.append("validate")

    def initialize(self, config, register_cleanup):
        self.calls.append("initialize")
        register_cleanup("clock", lambda: self.cleanup.append("clock"))
        register_cleanup("feed", lambda: self.cleanup.append("feed"))
        if self.fail_initialize:
            raise RuntimeError("injected partial initialization failure")

    def start(self):
        self.calls.append("start")
        if self.fail_start:
            raise RuntimeError("injected start failure")

    def pause(self):
        self.calls.append("pause")

    def resume(self):
        self.calls.append("resume")

    def stop(self):
        self.calls.append("stop")

    def close(self):
        self.calls.append("close")

    def recover(self, config, register_cleanup):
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
        def initialize(self, config, register_cleanup):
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
