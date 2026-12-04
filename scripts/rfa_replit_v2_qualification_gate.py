"""Offline v2 qualification evidence triage; never independently authorize release.

The caller must obtain the expected head/tree/blob mapping independently of
the receipt. Bytes and hashes only establish local consistency, not execution,
source authenticity, free billing, or authorization.
"""
from __future__ import annotations

import hashlib
import tomllib

from scripts.rfa_replit_manifest_gate import derive_native_pins, git_blob_sha
from scripts.rfa_replit_receipt_gate import SHA40, SHA256, _utc, evaluate
from scripts.rfa_replit_v2_log_claims import runtime_claim_matches, source_claim_matches
from scripts.rfa_replit_v2_pytest_evidence import stage_claim_matches

NATIVE = "2.0.0rc9"
PINS = {"python": "3.13.5", "implementation": "cpython",
        "releaselevel": "final", "serial": 0, "pandas": "3.1.0",
        "pgmpy": "1.0.0", "vectorbt": "1.2.1", "nautilus_trader": NATIVE}
NAUTILUS_TESTS = (
    "tests/test_nautilus.py", "tests/test_nautilus_v2_contract.py",
    "tests/test_nautilus_report_coverage_767.py",
    "tests/test_nautilus_financial_receipts_767.py",
    "tests/test_nautilus_signal_causality.py",
    "tests/test_nautilus_order_initiation.py",
    "tests/test_nautilus_persistent_folds.py",
    "tests/test_nautilus_walk_forward_clock.py",
)
COMPARISON_TESTS = (
    "tests/test_engine_comparison_contract.py",
    "tests/test_backtest_engine_contract.py", "tests/test_tri_engine_atomic.py",
)
PYTEST = ("python", "-m", "pytest", "-W", "error", "-q", "-ra", "--tb=short")
COMMANDS = {
    "install": ("python", "-m", "pip", "install", "-r", "requirements.txt",
                "-e", ".[dev,backtest_engines]"),
    "pgmpy_repair": ("python", "scripts/patch_pgmpy_1_0_0_invalid_escape.py"),
    "pgmpy_check": ("python", "scripts/patch_pgmpy_1_0_0_invalid_escape.py", "--check"),
    "pip_check": ("python", "-m", "pip", "check"),
    "cold_import": ("python", "-W", "error", "-c",
                    ('import pandas, pgmpy, nautilus_trader, vectorbt; '
                    'print("strict cold imports completed")')),
    "pytest": PYTEST,
    "nautilus": PYTEST + NAUTILUS_TESTS,
    "comparison": PYTEST + COMPARISON_TESTS,
    "ruff": ("python", "-m", "ruff", "check", "."),
}
MAX_LOG = 16 * 1024 * 1024


def _dict(value):
    return value if type(value) is dict else {}


def _zero(value):
    return type(value) is int and value == 0


def _log_matches(raw, digest):
    return (type(raw) is bytes and 0 < len(raw) <= MAX_LOG
            and type(digest) is str and SHA256.fullmatch(digest) is not None
            and hashlib.sha256(raw).hexdigest() == digest)


def evaluate_v2(receipt, *, expected_head, expected_tree, manifest,
                expected_manifest_blob, requirements, expected_requirements_blob,
                logs):
    """Return stage-specific blockers or review-only, never a release pass."""
    if type(expected_tree) is not str or not SHA40.fullmatch(expected_tree):
        raise ValueError("invalid trusted tree SHA")
    pins = derive_native_pins(manifest, expected_head=expected_head,
                              manifest_head=expected_head,
                              expected_blob=expected_manifest_blob)
    project = tomllib.loads(manifest.decode("utf-8"))["project"]
    if (pins["nautilus_trader"] != NATIVE
            or project["requires-python"] != "==3.13.5"
            or "pandas==3.1.0" not in project["dependencies"]
            or "pgmpy==1.0.0" not in project["dependencies"]):
        raise ValueError("v2 qualification requires exact runtime manifest")
    if (type(expected_requirements_blob) is not str
            or not SHA40.fullmatch(expected_requirements_blob)
            or git_blob_sha(requirements) != expected_requirements_blob):
        raise ValueError("requirements blob mismatch")
    report = evaluate(receipt, expected_head=expected_head,
                      expected_nautilus=NATIVE)
    issues = list(report["issues"])
    root = _dict(receipt)
    evidence = _dict(root.get("qualification_v2"))
    if evidence.get("schema") != "rfa/replit-qualification/2":
        issues.append("V2_QUALIFICATION_SCHEMA")
    for key, value in {
        "head_before": expected_head, "head_after": expected_head,
        "tree_before": expected_tree, "tree_after": expected_tree,
        "manifest_blob": expected_manifest_blob,
        "requirements_blob": expected_requirements_blob,
    }.items():
        if evidence.get(key) != value:
            issues.append("SOURCE_" + key.upper())
    if evidence.get("clean_before") is not True or evidence.get("clean_after") is not True:
        issues.append("SOURCE_DIRTY_OR_UNVERIFIED")
    runtime = _dict(evidence.get("runtime"))
    if (set(runtime) != set(PINS)
            or any(type(runtime[key]) is not type(value) or runtime[key] != value
                   for key, value in PINS.items())):
        issues.append("EXACT_RUNTIME_UNVERIFIED")
    stages = _dict(evidence.get("stages"))
    logs = _dict(logs)
    if set(stages) != set(COMMANDS) or set(logs) != set(COMMANDS) | {"source", "runtime"}:
        issues.append("EVIDENCE_INVENTORY_MISMATCH")
    stage_status = {}
    tests = _dict(root.get("tests"))
    run_start = _utc(tests.get("started_utc"))
    run_finish = _utc(tests.get("finished_utc"))
    previous_finish = run_start
    for name, command in COMMANDS.items():
        item = _dict(stages.get(name))
        started = _utc(item.get("started_utc"))
        finished = _utc(item.get("finished_utc"))
        time_valid = (None not in (run_start, run_finish, previous_finish, started, finished)
                      and run_start <= previous_finish <= started <= finished <= run_finish)
        if not time_valid:
            issues.append("STAGE_" + name.upper() + "_TIME_WINDOW")
        # Once chronology is broken, subsequent stages cannot establish the
        # serial collector sequence, even when their own timestamps look valid.
        previous_finish = finished if time_valid else None
        valid = (time_valid and item.get("argv") == list(command)
                 and _zero(item.get("exit_code"))
                 and _log_matches(logs.get(name), item.get("sha256")))
        legacy_name = {"nautilus": "nautilus_native",
                       "comparison": "vectorbt_native"}.get(name, name)
        legacy = _dict(_dict(root.get("tests")).get(legacy_name))
        valid = valid and stage_claim_matches(logs.get(name), item, legacy, name)
        stage_status[name] = "REVIEW_ONLY" if valid else "BLOCKED"
        if not valid:
            issues.append("STAGE_" + name.upper())
    if not _log_matches(logs.get("source"),
                        _dict(root.get("tests")).get("source_receipt_sha256")):
        issues.append("SOURCE_RECEIPT_BYTES_MISMATCH")
    elif not source_claim_matches(logs["source"], expected_head, expected_tree):
        issues.append("SOURCE_RECEIPT_CONTENT_MISMATCH")
    if not _log_matches(logs.get("runtime"), evidence.get("runtime_sha256")):
        issues.append("RUNTIME_RECEIPT_BYTES_MISMATCH")
    elif not runtime_claim_matches(logs["runtime"], PINS):
        issues.append("RUNTIME_RECEIPT_CONTENT_MISMATCH")
    report.update(schema=2, expected_tree=expected_tree,
                  target_manifest_blob=expected_manifest_blob,
                  target_requirements_blob=expected_requirements_blob,
                  stage_status=stage_status, issues=issues,
                  status="BLOCKED" if issues else "REVIEW_UNTRUSTED_RECEIPT",
                  manifest_mapping_independently_authenticated=False,
                  log_execution_independently_authenticated=False,
                  free_mode_independently_verified=False)
    return report
