"""CPython 3.13 diagnostic for transient warning-filter writes in Python code.

Not a certification mechanism: pure native code, other interpreters, child
processes and interference with sys.monitoring are outside its guarantees.
"""
from __future__ import annotations

import _thread
import json
import subprocess
import sys
import threading
import warnings
from pathlib import Path

STRICT = ("error", None, Warning, None, 0)
IGNORE = ("ignore", None, UserWarning, None, 0)
TOOL_ID = 4
TOOL_NAME = "rfa-warning-instruction-probe"


class InstructionMonitor:
    """Observe policy at Python instruction boundaries across the interpreter."""

    def __init__(self):
        self.checks = 0
        self.unsafe_instructions = 0
        self.unsafe_threads: set[int] = set()
        self.intact = False

    def observe(self, code, offset):
        self.checks += 1
        if not warnings.filters or warnings.filters[0] != STRICT:
            self.unsafe_instructions += 1
            self.unsafe_threads.add(threading.get_ident())

    def __enter__(self):
        monitoring = sys.monitoring
        monitoring.use_tool_id(TOOL_ID, TOOL_NAME)
        monitoring.register_callback(TOOL_ID, monitoring.events.INSTRUCTION, self.observe)
        monitoring.set_events(TOOL_ID, monitoring.events.INSTRUCTION)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        monitoring = sys.monitoring
        self.intact = (
            monitoring.get_tool(TOOL_ID) == TOOL_NAME
            and monitoring.get_events(TOOL_ID) == monitoring.events.INSTRUCTION
        )
        monitoring.set_events(TOOL_ID, 0)
        callback = monitoring.register_callback(TOOL_ID, monitoring.events.INSTRUCTION, None)
        self.intact = self.intact and callback == self.observe
        monitoring.free_tool_id(TOOL_ID)

    def report(self) -> dict:
        return {
            "checks": self.checks,
            "unsafe_instructions": self.unsafe_instructions,
            "unsafe_thread_count": len(self.unsafe_threads),
            "monitor_intact_at_exit": self.intact,
            "observed_policy_clean": self.intact and self.checks > 0
            and self.unsafe_instructions == 0,
        }


def item_write():
    original = warnings.filters[0]
    warnings.filters[0] = IGNORE
    warnings.filters[0] = original


def slice_write():
    original = warnings.filters[:1]
    warnings.filters[:1] = [IGNORE]
    warnings.filters[:1] = original


def thread_control(*, low_level: bool) -> dict:
    ready = threading.Event()
    run = threading.Event()
    done = threading.Event()

    def worker():
        ready.set()
        run.wait()
        try:
            item_write()
        finally:
            done.set()

    if low_level:
        worker_id = _thread.start_new_thread(worker, ())
    else:
        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        worker_id = thread.ident
    if not ready.wait(5):
        raise RuntimeError("worker did not start")
    with InstructionMonitor() as monitor:
        run.set()
        if not done.wait(5):
            raise RuntimeError("worker did not finish")
    if not low_level:
        thread.join(5)
        if thread.is_alive():
            raise RuntimeError("worker did not exit")
    result = monitor.report()
    result["worker_observed"] = worker_id in monitor.unsafe_threads
    return result


def child_receipt(*, suppress: bool) -> int:
    """An isolated positive or negative witness, not an application child."""
    startup_strict = bool(warnings.filters) and warnings.filters[0] == STRICT
    if suppress:
        warnings.simplefilter("ignore", UserWarning)
    raised = False
    try:
        warnings.warn("RFA child warning sentinel", UserWarning, stacklevel=2)
    except UserWarning:
        raised = True
    clean = startup_strict and raised and warnings.filters[0] == STRICT
    print(json.dumps({"startup_strict": startup_strict,
                      "sentinel_raised": raised, "observed_policy_clean": clean}))
    return 0 if clean else 1


def child_controls() -> dict:
    results = {}
    for name, flag in (("strict", "--child-strict"),
                       ("suppressed", "--child-suppressed")):
        process = subprocess.run(
            [sys.executable, "-I", "-S", "-W", "error", str(Path(__file__).resolve()), flag],
            check=False, capture_output=True, text=True, timeout=15,
        )
        receipt = json.loads(process.stdout)
        results[name] = {"exit_code": process.returncode, "receipt": receipt}
    return results


def main() -> int:
    if (
        sys.version_info[:2] != (3, 13)
        or sys.version_info[:3] == (3, 13, 11)
        or sys.version_info.releaselevel != "final"
        or "error" not in sys.warnoptions
    ):
        raise SystemExit("Requires supported CPython 3.13.x started with -W error")
    if not warnings.filters or warnings.filters[0] != STRICT:
        raise SystemExit("Strict startup rule missing")
    if sys.argv[1:] == ["--child-strict"]:
        return child_receipt(suppress=False)
    if sys.argv[1:] == ["--child-suppressed"]:
        return child_receipt(suppress=True)
    if sys.argv[1:]:
        raise SystemExit("Unrecognized instruction probe arguments")
    with InstructionMonitor() as clean:
        sum(range(10))
    with InstructionMonitor() as item:
        item_write()
    with InstructionMonitor() as sliced:
        slice_write()
    existing = thread_control(low_level=False)
    raw = thread_control(low_level=True)
    with InstructionMonitor() as tampered:
        sys.monitoring.set_events(TOOL_ID, 0)
    children = child_controls()
    controls = {
        "clean": clean.report(),
        "item": item.report(),
        "slice": sliced.report(),
        "preexisting_python_thread": existing,
        "low_level_python_thread": raw,
    }
    passed = (
        all(row["checks"] > 0 and row["monitor_intact_at_exit"] for row in controls.values())
        and clean.unsafe_instructions == 0
        and item.unsafe_instructions > 0
        and sliced.unsafe_instructions > 0
        and existing["worker_observed"]
        and raw["worker_observed"]
        and not tampered.intact
        and children["strict"] == {"exit_code": 0, "receipt": {
            "startup_strict": True, "sentinel_raised": True, "observed_policy_clean": True}}
        and children["suppressed"] == {"exit_code": 1, "receipt": {
            "startup_strict": True, "sentinel_raised": False, "observed_policy_clean": False}}
        and warnings.filters[0] == STRICT
    )
    print(json.dumps({"controls": controls, "child_controls": children,
                      "monitor_disable_detected": not tampered.intact, "controls_passed": passed,
                      "qualification_certified": False}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
