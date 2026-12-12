"""Attribute observed dependency warning-filter changes without repairing policy.

Fresh-process, import-only diagnostic. A Python profile observes warning API
and bound-list method changes; direct writes may only be seen at import
boundaries. Pure native writes, other threads and transient profiler
interference are not certified. No caller arguments or locals are recorded.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import warnings
from pathlib import Path

STRICT = ("error", None, Warning, None, 0)
DEPENDENCIES = (
    "numpy", "pandas", "pgmpy", "pgmpy.inference", "nautilus_trader",
    "nautilus_trader.backtest", "vectorbt", "openai", "pytest",
)
MAX_EVENTS = 256


def _strict() -> bool:
    return bool(warnings.filters) and warnings.filters[0] == STRICT


def _snapshot() -> list[str]:
    return [repr(rule) for rule in warnings.filters]


def _origin(frame) -> dict | None:
    # Skip warnings.py implementation frames to identify the external caller.
    while frame is not None:
        module = frame.f_globals.get("__name__")
        if module != "warnings":
            return {"module": module, "function": frame.f_code.co_name,
                    "line": frame.f_lineno}
        frame = frame.f_back
    return None


class Attribution:
    def __init__(self):
        self.stage = None
        self.previous = _snapshot()
        self.events = []
        self.changes = 0
        self.unattributed = 0
        self.intact = False
        self.ever_non_strict = not _strict()

    def record(self, boundary: str, origin: dict | None = None) -> None:
        after = _snapshot()
        self.ever_non_strict = self.ever_non_strict or not _strict()
        if after == self.previous:
            return
        self.changes += 1
        if origin is None:
            self.unattributed += 1
        if len(self.events) < MAX_EVENTS:
            self.events.append({"stage": self.stage, "boundary": boundary,
                                "origin": origin, "before": self.previous,
                                "after": after, "error_first_after": _strict()})
        self.previous = after

    def profile(self, frame, event, arg):
        if event == "c_return" and arg is warnings._filters_mutated:
            self.record("warnings._filters_mutated", _origin(frame))
        elif (event == "c_return"
              and getattr(arg, "__self__", None) is warnings.filters):
            self.record("warnings.filters." + getattr(arg, "__name__", "method"),
                        _origin(frame))
        elif event == "return" and frame.f_globals.get("__name__") == "warnings":
            self.record("warnings." + frame.f_code.co_name, _origin(frame))

    def __enter__(self):
        if sys.getprofile() is not None:
            raise RuntimeError("warning attribution requires an unprofiled fresh process")
        sys.setprofile(self.profile)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.intact = sys.getprofile() == self.profile
        sys.setprofile(None)
        self.record("monitor-exit")

    def report(self) -> dict:
        return {"observed_changes": self.changes, "unattributed_changes": self.unattributed,
                "events": self.events, "events_truncated": self.changes > len(self.events),
                "profile_intact_at_exit": self.intact,
                "ever_observed_non_strict": self.ever_non_strict}


def trace_imports(report: dict, modules=DEPENDENCIES, importer=importlib.import_module) -> None:
    """Populate a receipt even if a dependency import raises."""
    trace = Attribution()
    report.update({"startup_error_first": _strict(), "startup_filters": _snapshot(),
                   "import_steps": [], "complete": False, "qualification_certified": False})
    try:
        with trace:
            for name in modules:
                trace.stage = name
                before = _snapshot()
                importer(name)
                trace.record("import-boundary")
                report["import_steps"].append({"module": name, "before": before,
                                               "after": _snapshot(), "error_first": _strict()})
        report["complete"] = True
    finally:
        report["attribution"] = trace.report()
        report["final_filters"] = _snapshot()
        report["final_error_first"] = _strict()
        report["observed_policy_clean"] = (
            report["complete"] and trace.intact and not trace.ever_non_strict
            and report["startup_error_first"] and report["final_error_first"]
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if sys.version_info[:3] != (3, 13, 5) or "error" not in sys.warnoptions:
        raise SystemExit("Requires CPython 3.13.5 started with -W error")
    report = {}
    try:
        trace_imports(report)
    finally:
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["observed_policy_clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
