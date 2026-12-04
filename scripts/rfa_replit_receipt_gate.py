"""Read-only, fail-closed *self-reported* Replit E2E receipt triage.

This checker performs no network, test, Git, or broker operations. Its input is
untrusted JSON: even a structurally complete receipt is NOT independent proof
of a free Replit execution, a passing native test, or permission to merge.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if __package__:
    from .pytest_phase_evidence import phase_issues
    from .stage_log_evidence import STAGES as REQUIRED_STAGES, log_issues, read_stage_logs
else:
    from pytest_phase_evidence import phase_issues
    from stage_log_evidence import STAGES as REQUIRED_STAGES, log_issues, read_stage_logs

REPO = "Synthetic-RFA/reflexive-financial-analyst"
APP = "b623b915-5302-4951-85b7-092616a0b80c"
SHA40 = re.compile(r"[a-f0-9]{40}\Z")
SHA256 = re.compile(r"[a-f0-9]{64}\Z")
COUNTERS = ("passed", "failed", "skipped", "xfailed", "deselected", "warnings")
OPTIONAL_ADVERSE_COUNTERS = (
    "xpassed", "rerun", "reruns", "retry", "retries", "flaky",
    "error", "errors", "timeout", "timeouts", "interrupted",
)
MAX_RECEIPT_BYTES = 256_000
MAX_INVENTORY_BYTES = 4 * 1024 * 1024
SUPPORTED_NAUTILUS_PINS = ("1.231.0", "2.0.0rc9")
GATE_COMMANDS = {
    "pytest": ["python", "-m", "pytest", "-p", "scripts.rfa_pytest_inventory", "-W", "error"],
    "ruff": ["ruff", "check", "."],
    "pip_check": ["python", "-m", "pip", "check"],
}


def _mapping(obj: Any) -> dict[str, Any]:
    return obj if type(obj) is dict else {}


def _exact_true(obj: Any) -> bool:
    return type(obj) is bool and obj is True


def _positive_int(obj: Any) -> bool:
    return type(obj) is int and obj > 0


def _zero_int(obj: Any) -> bool:
    return type(obj) is int and obj == 0


def _utc(value: Any) -> datetime | None:
    if type(value) is not str or not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|\+00:00)",
        value,
    ):
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return None
    if dt.tzinfo is None or dt.utcoffset() != UTC.utcoffset(dt):
        return None
    return dt


def _stage_issues(
    tests: dict[str, Any], expected_head: str,
    start: datetime | None, finish: datetime | None,
) -> list[str]:
    """Validate structural claims, not log contents or actual execution."""
    issues: list[str] = []
    run_id = tests.get("run_id")
    if type(run_id) is not str or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", run_id):
        issues.append("RUN_ID_INVALID")
    stages = _mapping(tests.get("stages"))
    windows: dict[str, tuple[datetime, datetime]] = {}
    for name in REQUIRED_STAGES:
        stage = _mapping(stages.get(name))
        argv = stage.get("argv")
        digest = stage.get("log_sha256")
        began = _utc(stage.get("started_utc"))
        ended = _utc(stage.get("finished_utc"))
        if (
            stage.get("run_id") != run_id
            or stage.get("head_sha") != expected_head
            or stage.get("status") != "passed"
            or not _zero_int(stage.get("exit_code"))
            or type(argv) is not list
            or not argv
            or any(type(arg) is not str or not arg.strip() or "\x00" in arg for arg in argv)
            or (name in GATE_COMMANDS and argv != GATE_COMMANDS[name])
            or type(digest) is not str
            or not SHA256.fullmatch(digest)
            or start is None or finish is None or began is None or ended is None
            or not start <= began < ended <= finish
        ):
            issues.append(f"STAGE_{name.upper()}_INVALID")
        else:
            windows[name] = (began, ended)
    # Invalid/missing stages are already blocked above. Check the declared
    # causal edges independently of mapping order; downstream tests may run
    # in parallel after the dependency environment is checked.
    edges = [("dependency_install", "pip_check")]
    edges.extend(("pip_check", name) for name in REQUIRED_STAGES
                 if name not in ("dependency_install", "pip_check"))
    for prerequisite, dependent in edges:
        if (prerequisite in windows and dependent in windows
                and windows[dependent][0] < windows[prerequisite][1]):
            issues.append(f"STAGE_{dependent.upper()}_BEFORE_{prerequisite.upper()}_FINISH")
    return issues


def _nodeids(values: Any) -> set[str] | None:
    if type(values) is not list or not values:
        return None
    if any(
        type(node) is not str or not node or node != node.strip()
        or any(ord(char) < 32 or ord(char) == 127 for char in node)
        for node in values
    ):
        return None
    nodes = set(values)
    return nodes if len(nodes) == len(values) else None


def _inventory_issues(
    tests: dict[str, Any], expected_head: str,
    inventory: str | None, expected_inventory: str | None,
) -> list[str]:
    """Reconcile node identities with an operator-supplied expected manifest."""
    pytest = _mapping(tests.get("pytest"))
    try:
        if type(inventory) is not str or type(expected_inventory) is not str:
            raise ValueError("missing inventory")
        if any(len(value) > MAX_INVENTORY_BYTES or len(value.encode("utf-8")) > MAX_INVENTORY_BYTES
               for value in (inventory, expected_inventory)):
            raise ValueError("oversized inventory")
        actual = parse_receipt(inventory)
        expected = parse_receipt(expected_inventory)
    except (ValueError, UnicodeError):
        return ["PYTEST_INVENTORY_MISSING_OR_INVALID"]
    if type(actual) is not dict or type(expected) is not dict:
        return ["PYTEST_INVENTORY_MISSING_OR_INVALID"]
    issues = []
    if hashlib.sha256(inventory.encode("utf-8")).hexdigest() != pytest.get("inventory_sha256"):
        issues.append("PYTEST_INVENTORY_HASH_MISMATCH")
    if (actual.get("head_sha") != expected_head or expected.get("head_sha") != expected_head
            or actual.get("run_id") != tests.get("run_id")):
        issues.append("PYTEST_INVENTORY_IDENTITY_MISMATCH")
    planned = _nodeids(expected.get("nodeids"))
    collected = _nodeids(actual.get("collected"))
    records = actual.get("executed")
    if (type(records) is not list or any(type(record) is not dict for record in records)):
        return [*issues, "PYTEST_EXECUTED_INVENTORY_INVALID"]
    issues.extend(phase_issues(actual, records))
    executed = _nodeids([record.get("nodeid") for record in records])
    if planned is None or collected is None or executed is None:
        return [*issues, "PYTEST_INVENTORY_NODEIDS_INVALID"]
    if planned != collected or collected != executed:
        issues.append("PYTEST_INVENTORY_COVERAGE_MISMATCH")
    if any(record.get("outcome") != "passed" for record in records):
        issues.append("PYTEST_INVENTORY_NONPASS_OUTCOME")
    for name, count in (("collected", len(collected)), ("executed", len(executed)),
                        ("passed", len(executed)), ("errors", 0), ("xpassed", 0)):
        if type(pytest.get(name)) is not int or pytest[name] != count:
            issues.append("PYTEST_INVENTORY_COUNTER_MISMATCH")
            break
    return issues


def evaluate(
    receipt: Any, *, expected_head: str, expected_nautilus: str = "1.231.0",
    stage_logs: dict[str, bytes] | None = None,
    inventory: str | None = None, expected_inventory: str | None = None,
) -> dict[str, Any]:
    """Report missing evidence without believing caller-declared 'success'."""
    issues: list[str] = []
    if type(expected_head) is not str or not SHA40.fullmatch(expected_head):
        raise ValueError("expected_head must be a 40-character lowercase Git SHA")
    if type(expected_nautilus) is not str or expected_nautilus not in SUPPORTED_NAUTILUS_PINS:
        raise ValueError("expected_nautilus must be an explicitly supported version")
    root = _mapping(receipt)
    repl = _mapping(root.get("replit"))
    tests = _mapping(root.get("tests"))
    pytest = _mapping(tests.get("pytest"))
    ruff = _mapping(tests.get("ruff"))
    if repl.get("app_id") != APP:
        issues.append("REPLIT_APP_ID")
    if repl.get("agent_model") != "free agent model" or not _exact_true(repl.get("free_mode_verified")) or not _exact_true(repl.get("no_charge_verified")):
        issues.append("FREE_AGENT_OR_NO_CHARGE_UNVERIFIED")
    if repl.get("workspace_repo") != REPO or not _exact_true(repl.get("clean_checkout")):
        issues.append("NOT_CLEAN_ORIGINAL_RFA_CHECKOUT")
    if repl.get("workspace_head") != expected_head or tests.get("head_sha") != expected_head:
        issues.append("STALE_OR_MISMATCHED_HEAD")
    if repl.get("python") != "3.13.5":
        issues.append("PYTHON_NOT_3135")
    if repl.get("vectorbt") != "1.2.1" or repl.get("nautilus_trader") != expected_nautilus:
        issues.append("NATIVE_DISTRIBUTION_PINS_UNVERIFIED")
    if not _exact_true(tests.get("executed_locally")):
        issues.append("LOCAL_E2E_NOT_EXECUTED")
    if (
        pytest.get("status") != "passed"
        or not _positive_int(pytest.get("passed"))
        or any(not _zero_int(pytest.get(name)) for name in COUNTERS if name != "passed")
        or any(
            name in pytest and not _zero_int(pytest[name])
            for name in OPTIONAL_ADVERSE_COUNTERS
        )
    ):
        issues.append("PYTEST_NOT_CLEAN")
    if ruff.get("status") != "passed" or not _exact_true(ruff.get("executed")):
        issues.append("RUFF_NOT_CLEAN")
    for engine in ("vectorbt_native", "nautilus_native"):
        native = _mapping(tests.get(engine))
        if native.get("status") != "passed" or not _positive_int(native.get("executed")) or not _exact_true(native.get("actual_import")):
            issues.append(engine.upper() + "_NOT_EXECUTED")
    digest = tests.get("source_receipt_sha256")
    if type(digest) is not str or not SHA256.fullmatch(digest):
        issues.append("SOURCE_RECEIPT_HASH_MISSING")
    start, finish = _utc(tests.get("started_utc")), _utc(tests.get("finished_utc"))
    if start is None or finish is None or finish <= start:
        issues.append("INVALID_UTC_TEST_WINDOW")
    issues.extend(_stage_issues(tests, expected_head, start, finish))
    issues.extend(log_issues(_mapping(tests.get("stages")), stage_logs))
    issues.extend(_inventory_issues(tests, expected_head, inventory, expected_inventory))
    return {
        "schema": 6,
        "repository": REPO,
        "expected_head": expected_head,
        "expected_nautilus": expected_nautilus,
        "status": "REVIEW_UNTRUSTED_RECEIPT" if not issues else "BLOCKED",
        "issues": issues,
        "challenger_review_needed": True,
        "e2e_independently_verified": False,
        "merge_permitted": False,
        "broker_execution_allowed": False,
    }



def parse_receipt(content: str) -> Any:
    """Reject duplicate key overrides and non-finite JSON before evaluating."""
    def unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON field: {key}")
            result[key] = value
        return result

    def reject_nonfinite(value: str) -> None:
        raise ValueError(f"non-finite JSON constant: {value}")

    try:
        return json.loads(content, object_pairs_hook=unique_pairs, parse_constant=reject_nonfinite)
    except RecursionError as exc:
        raise ValueError("JSON nesting exceeds safe parser limits") from exc


def read_receipt(path: Path, *, max_bytes: int = MAX_RECEIPT_BYTES) -> str:
    """Read one bounded regular-file snapshot; do not follow links or block on FIFOs.

    The bytes are *still untrusted*. Local file metadata cannot attest that an
    external E2E ran or that Replit used a charge-free model.
    """
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_NONBLOCK"):
        raise ValueError("safe no-follow/nonblocking file-open flags unavailable")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise ValueError("receipt must be a singly linked regular file")
        if before.st_size > max_bytes:
            raise ValueError("receipt is too large")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read(max_bytes + 1)
            after = os.fstat(fd)
        if len(raw) > max_bytes:
            raise ValueError("receipt grew beyond limit during read")
        if (
            (before.st_size, before.st_mtime_ns, before.st_ctime_ns, before.st_nlink)
            != (after.st_size, after.st_mtime_ns, after.st_ctime_ns, after.st_nlink)
            or len(raw) != before.st_size
        ):
            raise ValueError("receipt changed during read")
    finally:
        os.close(fd)
    return raw.decode("utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--expected-head", required=True)
    parser.add_argument("--log-dir", type=Path, help="Directory containing six fixed stage log filenames")
    parser.add_argument("--inventory", type=Path, help="Actual pytest node inventory JSON")
    parser.add_argument("--expected-inventory", type=Path, help="Independently supplied expected node manifest JSON")
    parser.add_argument(
        "--expected-nautilus", choices=SUPPORTED_NAUTILUS_PINS, default="1.231.0",
        help="Trusted expected native pin from the audited target source, not the receipt",
    )
    args = parser.parse_args(argv)
    if sys.implementation.name != "cpython" or sys.version_info[:3] != (3, 13, 5):
        parser.error("only CPython 3.13.5 is supported")
    try:
        receipt = parse_receipt(read_receipt(args.receipt))
        logs = read_stage_logs(args.log_dir) if args.log_dir is not None else None
        report = evaluate(
            receipt, expected_head=args.expected_head, expected_nautilus=args.expected_nautilus,
            stage_logs=logs,
            inventory=read_receipt(args.inventory, max_bytes=MAX_INVENTORY_BYTES) if args.inventory else None,
            expected_inventory=read_receipt(args.expected_inventory, max_bytes=MAX_INVENTORY_BYTES) if args.expected_inventory else None,
        )
    except (OSError, ValueError, UnicodeError) as exc:
        parser.error(f"invalid local receipt: {exc}")
    print(json.dumps(report, sort_keys=True))
    return 3 if report["status"] == "REVIEW_UNTRUSTED_RECEIPT" else 1


if __name__ == "__main__":
    raise SystemExit(main())
