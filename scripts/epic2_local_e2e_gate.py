"""Fail-closed local, exact-head Epic #2 merge evidence preflight.

This verifies actual *test execution* and native imports when used in a
complete checkout. It never authorizes orders, capital, or main promotion.
Do not substitute source-only/mocked tests for the original funded ledger.
"""
from __future__ import annotations

import argparse
from datetime import UTC, datetime
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Callable, Sequence

EXACT_PYTHON = (3, 13, 5)
PINNED_ENGINES = {"vectorbt": "1.2.1", "nautilus_trader": "1.231.0"}
REQUIRED_SOURCES = (
    "reflexive/research/paper_event_ledger.py",
    "reflexive/research/paper_fills.py",
    "reflexive/research/paper_bar_source_windows.py",
    "reflexive/research/paper_multi_bar_event_bridge.py",
    "reflexive/research/engine_comparison.py",
    "reflexive/research/nautilus.py",
)
FOCUSED_TESTS = (
    "tests/test_paper_event_ledger.py",
    "tests/test_paper_multi_bar_event_bridge_453.py",
    "tests/test_paper_bar_policy_fingerprint_447.py",
    "tests/test_paper_cancel_request_ack_449.py",
    "tests/test_paper_fill_model_atomic_157.py",
    "tests/test_paper_fill_quote_age_end_451.py",
    "tests/test_tri_engine_atomic.py",
    "tests/test_engine_comparison_contract.py",
    "tests/test_nautilus.py",
    "tests/test_backtest_engine_contract.py",
)
# This local gate may certify that a given HEAD passed specified tests; it is
# never proof of signed venue quotes/broker fills or a capital release.
SUMMARY = re.compile(r"(?<!\d)(\d+) passed\b")
BANNED_SUMMARY = re.compile(r"\b\d+\s+(skipped|xfailed|xpassed|deselected|warnings?|errors?|failed|reruns?|flaky|retr(?:y|ies|ied))\b", re.I)
# A clean command line does not imply a complete test run if inherited
# environment settings can add --ignore or replace Git/Python source paths.
# Refuse opaque reconfiguration instead of silently downgrading exact-head
# evidence. These are operational admission controls, not a trusted sandbox.
UNTRUSTED_RUN_ENV = (
    "PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
    "PYTHONPATH", "PYTHONHOME", "GIT_DIR", "GIT_WORK_TREE",
    "GIT_INDEX_FILE", "GIT_CONFIG_COUNT", "GIT_CONFIG_GLOBAL",
    "GIT_CONFIG_SYSTEM", "GIT_CONFIG_PARAMETERS",
)


class GateFailed(RuntimeError):
    pass


def _run(argv: Sequence[str], cwd: Path, timeout: int = 900) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(argv), cwd=cwd, text=True, capture_output=True,
                          check=False, timeout=timeout)


def _ok(process: subprocess.CompletedProcess[str], label: str) -> str:
    if process.returncode != 0:
        raise GateFailed(f"{label} failed (exit={process.returncode}); no E2E attestation")
    return process.stdout.strip()


def _pytest_success(result: subprocess.CompletedProcess[str], label: str) -> int:
    output = result.stdout + "\n" + result.stderr
    if result.returncode != 0 or BANNED_SUMMARY.search(output):
        raise GateFailed(f"{label} failed, skipped, deselected or warned")
    match = SUMMARY.search(output)
    if match is None or int(match.group(1)) == 0:
        raise GateFailed(f"{label} produced no positive test execution receipt")
    return int(match.group(1))


def assess(repo: Path, *, expected_head: str,
           run: Callable[..., subprocess.CompletedProcess[str]] = _run,
           python: tuple[int, int, int] | None = None,
           versions: dict[str, str] | None = None) -> dict:
    """Return nonauthorizing, fail-closed evidence for an unmodified repo HEAD.

    Dependencies are injectable for unit tests ONLY. Actual command-line use
    always executes real subprocesses and reads actual installed versions.
    """
    repo = repo.resolve()
    report = {
        "schema": "rfa/epic2-exact-head-local-e2e-gate/1",
        "at_utc": datetime.now(UTC).isoformat(),
        "repo": str(repo),
        "head_sha": None,
        "expected_head_sha": expected_head,
        "source_sha256": {},
        "focused_passed": None,
        "full_passed": None,
        "engines": {},
        "ruff_passed": False,
        "e2e_passed": False,
        "gate_logic_passed": False,
        "instrumented_test": bool(run is not _run or python is not None or versions is not None),
        "broker_execution_allowed": False,
        "new_risk_authorized": False,
        "promotion_authorized": False,
        "venue_source_attested": False,
        "original_broker_fills_attested": False,
        "reason": None,
    }
    try:
        if not re.fullmatch(r"[a-f0-9]{40}", expected_head):
            raise GateFailed("expected PR head must be an exact 40-character SHA")
        actual_python = python if python is not None else sys.version_info[:3]
        if actual_python != EXACT_PYTHON:
            raise GateFailed(f"exact CPython 3.13.5 required, found {actual_python!r}")
        active_overrides = sorted(name for name in UNTRUSTED_RUN_ENV
                                  if os.environ.get(name))
        if active_overrides:
            raise GateFailed("untrusted local test/git environment overrides: "
                             + ", ".join(active_overrides))
        # A clean Git commit can track a symlink whose actual source is
        # mutable outside that commit. Do not certify such source or tests.
        # Resolving the complete path also rejects symlinked parent folders.
        e2e_paths = ("pyproject.toml", ".python-version", *REQUIRED_SOURCES,
                     *FOCUSED_TESTS)
        if any((repo / path).resolve() != repo / path
               for path in e2e_paths):
            raise GateFailed("symlink or outside-checkout E2E source path prohibited")
        if not (repo / "pyproject.toml").is_file() or not (repo / ".python-version").is_file():
            raise GateFailed("missing original Python policy files")
        if (repo / ".python-version").read_text().strip() != "3.13.5":
            raise GateFailed(".python-version is not exactly 3.13.5")
        import tomllib
        with (repo / "pyproject.toml").open("rb") as inp:
            project = tomllib.load(inp)
        if project.get("project", {}).get("requires-python") != "==3.13.5":
            raise GateFailed("pyproject must require exactly ==3.13.5")
        missing = [p for p in (*REQUIRED_SOURCES, *FOCUSED_TESTS)
                   if not (repo / p).is_file()]
        if missing:
            raise GateFailed("missing unmocked source/tests: " + ", ".join(missing[:6]))
        head = _ok(run(("git", "rev-parse", "HEAD"), repo), "git HEAD")
        if not re.fullmatch(r"[a-f0-9]{40}", head):
            raise GateFailed("not a valid complete git commit SHA")
        report["head_sha"] = head
        if head != expected_head:
            raise GateFailed("local HEAD does not match expected PR head SHA")
        if _ok(run(("git", "status", "--porcelain"), repo), "git status"):
            raise GateFailed("dirty or untracked worktree; no exact-head attestation")
        report["source_sha256"] = {
            path: hashlib.sha256((repo / path).read_bytes()).hexdigest()
            for path in REQUIRED_SOURCES
        }
        for package, target in PINNED_ENGINES.items():
            observed = (versions or {}).get(package) if versions is not None else metadata.version(package)
            report["engines"][package] = observed
            if observed != target:
                raise GateFailed(f"{package} must be pinned to {target}, got {observed}")
        # Check actual native imports in an isolated Python process. A package
        # metadata check alone does NOT prove its CPython wheel can load.
        command = (sys.executable, "-c",
                   "import nautilus_trader; import vectorbt; print('native-imports-ok')")
        if _ok(run(command, repo), "native engine imports") != "native-imports-ok":
            raise GateFailed("native engine imports not positively attested")
        testbase = (sys.executable, "-m", "pytest", "-q", "-W", "error", "-ra")
        report["focused_passed"] = _pytest_success(
            run((*testbase, *FOCUSED_TESTS), repo), "original funded/tri-engine suite")
        report["full_passed"] = _pytest_success(
            run((*testbase, "tests"), repo), "complete repository suite")
        _ok(run((sys.executable, "-m", "ruff", "check", "."), repo), "Ruff")
        report["ruff_passed"] = True
        if _ok(run(("git", "rev-parse", "HEAD"), repo), "final HEAD") != head:
            raise GateFailed("git HEAD moved during local tests")
        if _ok(run(("git", "status", "--porcelain"), repo), "final git status"):
            raise GateFailed("worktree changed during local tests")
        report["gate_logic_passed"] = True
        if report["instrumented_test"]:
            report["reason"] = "instrumented test inputs cannot attest genuine E2E execution"
        else:
            report["e2e_passed"] = True
    except (GateFailed, FileNotFoundError, OSError, subprocess.TimeoutExpired,
            metadata.PackageNotFoundError, ValueError) as exc:
        report["reason"] = type(exc).__name__ + ": " + str(exc)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--expected-head", required=True, help="exact 40-character PR head commit SHA")
    parser.add_argument("--output", type=Path, help="optional evidence JSON outside repo")
    args = parser.parse_args(argv)
    if args.output is not None and args.output.resolve().is_relative_to(args.repo.resolve()):
        parser.error("evidence output must be outside the tested git checkout")
    result = assess(args.repo, expected_head=args.expected_head)
    serialized = json.dumps(result, sort_keys=True, indent=2)
    if args.output:
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0 if result["e2e_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
