"""Diagnostic strict-warning monitor for the qualification runner.

Run with Python 3.13.5 -W error, from the immutable target snapshot.
This is test infrastructure, never a runtime warning-policy override.
Run the import and pytest phases in separate fresh processes. A clean
phase result is necessary, not sufficient: uninstrumented direct filter
writes, native code and subprocesses need separate evidence. Use
--instruction-monitor for a separate, potentially expensive Python-instruction
phase. It is not a native or child-process certification mechanism.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import threading
import warnings
from contextlib import nullcontext
from pathlib import Path

if __package__:
    from .rfa_warning_dependency_probe import probe_dependency_filters
    from .rfa_warning_instruction_probe import InstructionMonitor
else:
    from rfa_warning_dependency_probe import probe_dependency_filters
    from rfa_warning_instruction_probe import InstructionMonitor

STRICT = ("error", None, Warning, None, 0)
DEPENDENCIES = (
    "numpy", "pandas", "pgmpy", "pgmpy.inference", "nautilus_trader",
    "nautilus_trader.backtest", "vectorbt", "openai", "pytest",
)


def error_first() -> bool:
    return bool(warnings.filters) and warnings.filters[0] == STRICT


def filter_snapshot() -> list[str]:
    return [repr(rule) for rule in warnings.filters]


class Audit:
    """Record violations even if the caller subsequently restores the filters."""

    def __init__(self, phase: str):
        self.phase = phase
        self.checks = 0
        self.violations = 0
        self.examples = []
        self.warning_emissions = []
        self.initial = filter_snapshot()
        self.previous_profile = None
        self.previous_thread_profile = None
        self.profile_intact = False
        self.collected = None
        self.call_reports = 0
        self.active = False
        self.direct_mutation_checks = 0
        self.profiler_changes = 0
        self.external_process_events = 0
        self.preexisting_threads = []

    def check(self, boundary: str) -> None:
        self.checks += 1
        if not error_first():
            self.violations += 1
            if len(self.examples) < 100:
                self.examples.append({
                    "boundary": boundary,
                    "filters": filter_snapshot(),
                })

    def profile(self, frame, event, arg):
        # CPython's normal filter APIs call _filters_mutated. Python return
        # events also observe catch_warnings context entry/exit and changes.
        if event == "c_return" and arg is warnings._filters_mutated:
            self.check("warnings._filters_mutated")
        elif (event == "c_return"
              and getattr(arg, "__self__", None) is warnings.filters):
            # Detect bound list methods (insert/pop/clear/etc.), not STORE_SUBSCR.
            self.direct_mutation_checks += 1
            self.check("warnings.filters." + getattr(arg, "__name__", "method"))
        elif event == "return" and frame.f_globals.get("__name__") == "warnings":
            self.check("warnings." + frame.f_code.co_name)

    def audit_event(self, event, args):
        # Audit hooks survive sys.setprofile(None). Do not store command-line
        # arguments or environment values: they could contain secrets.
        if not self.active:
            return
        if event == "sys.setprofile":
            self.profiler_changes += 1
        elif event in {"subprocess.Popen", "os.system", "os.exec", "os.fork",
                       "os.forkpty", "os.posix_spawn", "os.spawn"}:
            self.external_process_events += 1

    def __enter__(self):
        self.previous_profile = sys.getprofile()
        self.previous_thread_profile = threading.getprofile()
        if self.previous_profile is not None or self.previous_thread_profile is not None:
            raise RuntimeError("warning audit requires an unprofiled fresh process")
        self.preexisting_threads = [
            thread.name for thread in threading.enumerate()
            if thread is not threading.current_thread()
        ]
        self.check("start")
        sys.addaudithook(self.audit_event)
        threading.setprofile(self.profile)
        sys.setprofile(self.profile)
        self.active = True
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.profile_intact = (
            sys.getprofile() == self.profile
            and threading.getprofile() == self.profile
        )
        self.active = False
        sys.setprofile(self.previous_profile)
        threading.setprofile(self.previous_thread_profile)
        self.check("end")

    def pytest_sessionstart(self, session):
        self.check("pytest_sessionstart")

    def pytest_collection_finish(self, session):
        self.collected = len(session.items)
        self.check("pytest_collection_finish")

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            self.call_reports += 1

    def pytest_runtest_setup(self, item):
        self.check("setup:" + item.nodeid)

    def pytest_runtest_call(self, item):
        self.check("call:" + item.nodeid)

    def pytest_runtest_teardown(self, item):
        self.check("teardown:" + item.nodeid)

    def pytest_runtest_logfinish(self, nodeid, location):
        self.check("finished:" + nodeid)

    def pytest_warning_recorded(self, warning_message, when, nodeid, location):
        self.warning_emissions.append({
            "category": warning_message.category.__name__,
            "message": str(warning_message.message),
            "when": when,
            "nodeid": nodeid,
        })

    def report(self) -> dict:
        return {
            "phase": self.phase,
            "checks": self.checks,
            "profile_intact": self.profile_intact,
            "collected": self.collected,
            "call_reports": self.call_reports,
            "direct_mutation_checks": self.direct_mutation_checks,
            "profiler_changes": self.profiler_changes,
            "external_process_events": self.external_process_events,
            "preexisting_threads": self.preexisting_threads,
            "violations": self.violations,
            "examples": self.examples,
            "warning_emissions": self.warning_emissions,
            "initial_filters": self.initial,
            "final_filters": filter_snapshot(),
        }


def sentinel(category: type[Warning]) -> bool:
    try:
        warnings.warn("RFA strict-warning sentinel", category, stacklevel=2)
    except category:
        return True
    return False


def self_check() -> dict:
    # Never let the positive/negative controls repair the audited process's
    # actual startup filter precedence. Restore the original list and rules.
    original = warnings.filters
    before = original[:]
    with warnings.catch_warnings():
        result = _self_check_isolated()
    result["startup_filters_preserved"] = (
        warnings.filters is original and warnings.filters == before
    )
    return result


def _self_check_isolated() -> dict:
    warnings.simplefilter("error")
    positive = Audit("positive-control")
    with positive:
        raised = sentinel(UserWarning)
    negative = Audit("transient-suppression-control")
    with negative, warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="RFA negative control", category=UserWarning,
        )
    direct = Audit("direct-list-method-control")
    with direct, warnings.catch_warnings():
        warnings.filters.insert(0, ("ignore", None, UserWarning, None, 0))
        warnings.filters.pop(0)
    replacement = Audit("profiler-replacement-control")
    with replacement:
        sys.setprofile(None)
        sys.setprofile(replacement.profile)
    return {
        "direct_list_suppression_detected": direct.violations > 0,
        "direct_list_mutation_checks": direct.direct_mutation_checks,
        "profiler_replacement_detected": replacement.profiler_changes >= 2,
        "positive_sentinel_raised": raised,
        "positive_violations": positive.violations,
        "profiles_intact": positive.profile_intact and negative.profile_intact,
        "transient_suppression_detected": negative.violations > 0,
        "strict_restored": error_first(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--self-check", action="store_true")
    modes.add_argument("--imports-only", action="store_true")
    parser.add_argument("--instruction-monitor", action="store_true",
                        help="also observe policy at Python instruction boundaries")
    parser.add_argument("--dependency-probes", action="store_true",
                        help="replay the eight known witnesses after dependency imports")
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.dependency_probes and not args.imports_only:
        parser.error("--dependency-probes requires --imports-only")
    if (
        sys.version_info[:2] != (3, 13)
        or sys.version_info[:3] == (3, 13, 11)
        or sys.version_info.releaselevel != "final"
        or "error" not in sys.warnoptions
    ):
        raise SystemExit("Requires supported CPython 3.13.x started with -W error")
    startup = {"error_first": error_first(), "filters": filter_snapshot(),
               "warnoptions": list(sys.warnoptions)}
    controls = self_check()
    control_ok = (
        controls["positive_sentinel_raised"]
        and controls["positive_violations"] == 0
        and controls["profiles_intact"]
        and controls["transient_suppression_detected"]
        and controls["direct_list_suppression_detected"]
        and controls["profiler_replacement_detected"]
        and controls["strict_restored"]
        and controls["startup_filters_preserved"]
    )
    report = {"startup": startup, "controls": controls, "qualification_certified": False,
              "instruction_monitor_requested": args.instruction_monitor,
              "instruction_monitor": None, "dependency_probes_requested": args.dependency_probes,
              "dependency_probes": None, "observed_policy_clean": False}
    if args.self_check or not control_ok:
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return 0 if control_ok else 1

    report["limitations"] = [
        "Without instruction monitoring, direct item/slice writes may escape detection.",
        "Instruction monitoring covers Python instructions, not all native writes or interpreters.",
        "Transient monitor interference followed by restoration may escape detection.",
        "Process launch events are counted, not child warning-policy evidence.",
        "Profiler changes are counted; their exact effect requires separate evidence.",
        "Generic sentinels do not exercise every dependency-specific message.",
    ]
    monitor = InstructionMonitor() if args.instruction_monitor else None
    context = monitor if monitor is not None else nullcontext()
    if args.imports_only:
        if args.pytest_args:
            parser.error("--imports-only does not accept pytest arguments")
        imports = Audit("dependency-imports")
        steps = []
        try:
            with context, imports:
                for name in DEPENDENCIES:
                    before = filter_snapshot()
                    importlib.import_module(name)
                    imports.check("imported:" + name)
                    steps.append({
                        "module": name, "before": before,
                        "after": filter_snapshot(),
                        "cumulative_violations": imports.violations,
                    })
                if args.dependency_probes:
                    report["dependency_probes"] = probe_dependency_filters()
        finally:
            report["imports"] = imports.report()
            report["instruction_monitor"] = monitor.report() if monitor is not None else None
            report["import_steps"] = steps
            args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        report["observed_policy_clean"] = (
            startup["error_first"] and imports.violations == 0
            and imports.profile_intact and imports.profiler_changes == 0
            and imports.external_process_events == 0 and not imports.preexisting_threads
            and (monitor is None or monitor.report()["observed_policy_clean"])
            and (not args.dependency_probes or report["dependency_probes"]["observed_policy_clean"])
        )
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return 0 if report["observed_policy_clean"] else 1

    # Do not preload dependencies before pytest starts. Pytest must be able to
    # install its assertion rewrite hooks before importing autoloaded plugins.
    # Import diagnostics above are a separate fresh-process command, not a
    # prerequisite import operation inside this pytest process.
    runtime = Audit("pytest-fresh-process")
    pytest_args = args.pytest_args
    if pytest_args[:1] == ["--"]:
        pytest_args = pytest_args[1:]
    sentinels = {}
    exit_code = None
    try:
        with context, runtime:
            sentinels = {category.__name__: sentinel(category) for category in (
                Warning, UserWarning, DeprecationWarning, RuntimeWarning,
                FutureWarning, ImportWarning, ResourceWarning,
            )}
            pytest = importlib.import_module("pytest")
            runtime.check("pytest-imported")
            exit_code = int(pytest.main(["-W", "error", *pytest_args], plugins=[runtime]))
    finally:
        report["runtime"] = runtime.report()
        report["instruction_monitor"] = monitor.report() if monitor is not None else None
        report["sentinels"] = sentinels
        report["pytest_exit_code"] = exit_code
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["observed_policy_clean"] = (
        startup["error_first"] and runtime.violations == 0
        and runtime.profile_intact and runtime.profiler_changes == 0
        and runtime.external_process_events == 0 and not runtime.preexisting_threads
        and (monitor is None or monitor.report()["observed_policy_clean"])
        and not runtime.warning_emissions and all(sentinels.values())
        and exit_code == 0 and runtime.collected is not None
        and runtime.collected > 0 and runtime.call_reports == runtime.collected
    )
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["observed_policy_clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
