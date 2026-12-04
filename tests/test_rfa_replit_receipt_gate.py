"""No-agent, no-network adversarial tests for the Replit receipt triage gate."""
from __future__ import annotations

from copy import deepcopy

import pytest

from scripts.rfa_replit_receipt_gate import APP, REPO, evaluate

HEAD = "a" * 40


def good() -> dict:
    from test_rfa_replit_stage_receipts import receipt

    value = receipt()
    value["replit"]["nautilus_trader"] = "1.231.0"
    value["tests"]["started_utc"] = "2026-11-22T12:00:00Z"
    value["tests"]["finished_utc"] = "2026-11-22T12:04:00+00:00"
    for stage in value["tests"]["stages"].values():
        stage["started_utc"] = stage["started_utc"].replace("2026-11-29", "2026-11-22")
        stage["finished_utc"] = stage["finished_utc"].replace("2026-11-29", "2026-11-22")
    return value


def historical_summary() -> dict:
    return {
        "replit": {
            "app_id": APP, "agent_model": "free agent model",
            "free_mode_verified": True, "no_charge_verified": True,
            "workspace_repo": REPO, "workspace_head": HEAD, "clean_checkout": True,
            "python": "3.13.5", "vectorbt": "1.2.1", "nautilus_trader": "1.231.0",
        },
        "tests": {
            "head_sha": HEAD, "executed_locally": True,
            "pytest": {"status": "passed", "passed": 120, "failed": 0, "skipped": 0, "xfailed": 0, "deselected": 0, "warnings": 0},
            "ruff": {"status": "passed", "executed": True},
            "vectorbt_native": {"status": "passed", "executed": 12, "actual_import": True},
            "nautilus_native": {"status": "passed", "executed": 9, "actual_import": True},
            "source_receipt_sha256": "b" * 64,
            "started_utc": "2026-11-22T12:00:00Z", "finished_utc": "2026-11-22T12:04:00+00:00",
        },
    }


def test_positive_receipt_still_requires_independent_review():
    from test_pytest_inventory import inventory_kwargs
    from test_rfa_replit_stage_receipts import stage_logs

    result = evaluate(good(), expected_head=HEAD, stage_logs=stage_logs(), **inventory_kwargs())
    assert result["status"] == "REVIEW_UNTRUSTED_RECEIPT"
    assert result["issues"] == []
    assert result["merge_permitted"] is False
    assert result["e2e_independently_verified"] is False
    assert result["broker_execution_allowed"] is False


@pytest.mark.parametrize(("path", "value", "issue"), [
    (("replit", "agent_model"), "paid agent", "FREE_AGENT_OR_NO_CHARGE_UNVERIFIED"),
    (("replit", "free_mode_verified"), 1, "FREE_AGENT_OR_NO_CHARGE_UNVERIFIED"),
    (("replit", "no_charge_verified"), "true", "FREE_AGENT_OR_NO_CHARGE_UNVERIFIED"),
    (("replit", "workspace_repo"), "scaffold", "NOT_CLEAN_ORIGINAL_RFA_CHECKOUT"),
    (("replit", "clean_checkout"), 1, "NOT_CLEAN_ORIGINAL_RFA_CHECKOUT"),
    (("replit", "workspace_head"), "c" * 40, "STALE_OR_MISMATCHED_HEAD"),
    (("tests", "head_sha"), "c" * 40, "STALE_OR_MISMATCHED_HEAD"),
    (("replit", "python"), "3.12.12", "PYTHON_NOT_3135"),
    (("replit", "vectorbt"), "missing", "NATIVE_DISTRIBUTION_PINS_UNVERIFIED"),
    (("replit", "nautilus_trader"), "unknown", "NATIVE_DISTRIBUTION_PINS_UNVERIFIED"),
    (("tests", "executed_locally"), False, "LOCAL_E2E_NOT_EXECUTED"),
    (("tests", "pytest"), {}, "PYTEST_NOT_CLEAN"),
    (("tests", "ruff"), {"status": "passed"}, "RUFF_NOT_CLEAN"),
    (("tests", "vectorbt_native"), {"status": "passed", "executed": True, "actual_import": True}, "VECTORBT_NATIVE_NOT_EXECUTED"),
    (("tests", "nautilus_native"), {"status": "passed", "executed": 9, "actual_import": 1}, "NAUTILUS_NATIVE_NOT_EXECUTED"),
    (("tests", "source_receipt_sha256"), "fake", "SOURCE_RECEIPT_HASH_MISSING"),
    (("tests", "started_utc"), "2026-11-23T12:00:00Z", "INVALID_UTC_TEST_WINDOW"),
    (("tests", "finished_utc"), "2026-11-22T13:00:00-05:00", "INVALID_UTC_TEST_WINDOW"),
    (("tests", "pytest"), {"status": "passed", "passed": 120, "failed": 0, "skipped": 1, "xfailed": 0, "deselected": 0, "warnings": 0}, "PYTEST_NOT_CLEAN"),
    (("tests", "pytest"), {"status": "passed", "passed": 120, "failed": False, "skipped": 0, "xfailed": 0, "deselected": 0, "warnings": 0}, "PYTEST_NOT_CLEAN"),
])
def test_adversarial_input_fails_closed(path, value, issue):
    receipt = good()
    receipt[path[0]][path[1]] = value
    result = evaluate(receipt, expected_head=HEAD)
    assert result["status"] == "BLOCKED"
    assert issue in result["issues"]
    assert not result["merge_permitted"]


@pytest.mark.parametrize("receipt", [None, [], {}, {"replit": [], "tests": "fake"}])
def test_missing_sections_fail_closed(receipt):
    result = evaluate(receipt, expected_head=HEAD)
    assert result["status"] == "BLOCKED"
    assert result["issues"]


@pytest.mark.parametrize("bad", ["", "A" * 40, "a" * 39, True, 12])
def test_invalid_expected_sha_rejected(bad):
    with pytest.raises(ValueError):
        evaluate(good(), expected_head=bad)


def test_input_not_mutated():
    receipt = good()
    frozen = deepcopy(receipt)
    evaluate(receipt, expected_head=HEAD)
    assert receipt == frozen


def test_duplicate_nested_json_evidence_rejected():
    from scripts.rfa_replit_receipt_gate import parse_receipt
    with pytest.raises(ValueError, match="duplicate"):
        parse_receipt('{"replit":{"agent_model":"paid agent","agent_model":"free agent model"},"tests":{}}')


def test_nonfinite_json_evidence_rejected():
    from scripts.rfa_replit_receipt_gate import parse_receipt
    with pytest.raises(ValueError, match="non-finite"):
        parse_receipt('{"replit":{"free_mode_verified":NaN},"tests":{}}')


def test_untrusted_apparent_success_never_has_zero_process_exit(tmp_path):
    import json

    from scripts.rfa_replit_receipt_gate import main

    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(good()), encoding="utf-8")
    assert main(["--receipt", str(path), "--expected-head", HEAD]) != 0


def test_legacy_summary_without_stages_is_blocked():
    result = evaluate(historical_summary(), expected_head=HEAD)
    assert result["status"] == "BLOCKED"
    assert "STAGE_PYTEST_INVALID" in result["issues"]
