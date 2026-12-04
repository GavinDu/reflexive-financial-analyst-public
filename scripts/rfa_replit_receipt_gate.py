"""Read-only, fail-closed *self-reported* Replit E2E receipt triage.

This checker performs no network, test, Git, or broker operations. Its input is
untrusted JSON: even a structurally complete receipt is NOT independent proof
of a free Replit execution, a passing native test, or permission to merge.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import stat
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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
SUPPORTED_NAUTILUS_PINS = ("1.231.0", "2.0.0rc9")


def _mapping(obj: Any) -> dict[str, Any]:
    return obj if type(obj) is dict else {}


def _exact_true(obj: Any) -> bool:
    return type(obj) is bool and obj is True


def _positive_int(obj: Any) -> bool:
    return type(obj) is int and obj > 0


def _zero_int(obj: Any) -> bool:
    return type(obj) is int and obj == 0


def _utc(value: Any) -> datetime | None:
    # CPython accepts arbitrary date/time separators, including Z.
    # Preserve rejection of embedded Z; only a final Z denotes UTC.
    if (type(value) is not str or "Z" in value[:-1]
            or re.search(r"[.,][0-9]{7,}", value)
            or re.search(r"[+-][0-9]{2}(?::?[0-9]{2}){0,2}[.,][0-9]+\Z", value)):
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return None
    if dt.tzinfo is None or dt.utcoffset() != UTC.utcoffset(dt):
        return None
    return dt


def evaluate(
    receipt: Any, *, expected_head: str, expected_nautilus: str = "1.231.0"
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
    if start is None or finish is None or finish < start:
        issues.append("INVALID_UTC_TEST_WINDOW")
    return {
        "schema": 1,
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


def read_receipt(path: Path) -> str:
    """Read one bounded regular-file snapshot; do not follow links or block on FIFOs.

    The bytes are *still untrusted*. Local file metadata cannot attest that an
    external E2E ran or that Replit used a charge-free model.
    """
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_NONBLOCK"):
        raise ValueError("safe no-follow/nonblocking file-open flags unavailable")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("receipt must be a regular file")
        if before.st_size > MAX_RECEIPT_BYTES:
            raise ValueError("receipt is too large")
        raw = stream.read(MAX_RECEIPT_BYTES + 1)
        after = os.fstat(stream.fileno())
        if len(raw) > MAX_RECEIPT_BYTES:
            raise ValueError("receipt grew beyond limit during read")
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns) or len(raw) != before.st_size:
            raise ValueError("receipt changed during read")
    return raw.decode("utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--expected-head", required=True)
    parser.add_argument(
        "--expected-nautilus", choices=SUPPORTED_NAUTILUS_PINS, default="1.231.0",
        help="Trusted expected native pin from the audited target source, not the receipt",
    )
    args = parser.parse_args(argv)
    if sys.implementation.name != "cpython" or sys.version_info[:3] != (3, 13, 5):
        parser.error("only CPython 3.13.5 is supported")
    try:
        receipt = parse_receipt(read_receipt(args.receipt))
        report = evaluate(
            receipt, expected_head=args.expected_head, expected_nautilus=args.expected_nautilus
        )
    except (OSError, ValueError, UnicodeError) as exc:
        parser.error(f"invalid local receipt: {exc}")
    print(json.dumps(report, sort_keys=True))
    return 3 if report["status"] == "REVIEW_UNTRUSTED_RECEIPT" else 1


if __name__ == "__main__":
    raise SystemExit(main())
