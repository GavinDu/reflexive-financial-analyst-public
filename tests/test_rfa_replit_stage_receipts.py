"""Adversarial fixtures for stage-level self-reported execution metadata."""
import hashlib
from copy import deepcopy

import pytest

from scripts.rfa_replit_receipt_gate import APP, REPO, evaluate

HEAD = "a" * 40
START = "2026-11-29T12:00:00Z"
END = "2026-11-29T12:01:00Z"
COMMANDS = {
    "dependency_install": ["python", "-m", "pip", "install", "-r", "requirements.txt"],
    "pip_check": ["python", "-m", "pip", "check"],
    "pytest": ["python", "-m", "pytest", "-p", "scripts.rfa_pytest_inventory", "-W", "error"],
    "ruff": ["ruff", "check", "."],
    "vectorbt_native": ["python", "-m", "pytest", "tests/test_vectorbt.py", "-W", "error"],
    "nautilus_native": ["python", "-m", "pytest", "tests/test_nautilus.py", "-W", "error"],
}


def stage_window(name):
    install_end = "2026-11-29T12:00:10Z"
    check_end = "2026-11-29T12:00:20Z"
    if name == "dependency_install":
        return {"started_utc": START, "finished_utc": install_end}
    if name == "pip_check":
        return {"started_utc": install_end, "finished_utc": check_end}
    return {"started_utc": check_end, "finished_utc": END}


def stage_logs():
    return {name: f"synthetic {name}\n".encode() for name in COMMANDS}


def receipt():
    from test_pytest_inventory import summary_fields

    return {
        "replit": {
            "app_id": APP, "agent_model": "free agent model",
            "free_mode_verified": True, "no_charge_verified": True,
            "workspace_repo": REPO, "workspace_head": HEAD, "clean_checkout": True,
            "python": "3.13.5", "vectorbt": "1.2.1", "nautilus_trader": "2.0.0rc9",
        },
        "tests": {
            "head_sha": HEAD, "executed_locally": True, "run_id": "run-01",
            "pytest": {**summary_fields(), "status": "passed", "passed": 120, "failed": 0, "skipped": 0,
                       "xfailed": 0, "deselected": 0, "warnings": 0},
            "ruff": {"status": "passed", "executed": True},
            "vectorbt_native": {"status": "passed", "executed": 12, "actual_import": True},
            "nautilus_native": {"status": "passed", "executed": 9, "actual_import": True},
            "source_receipt_sha256": "b" * 64, "started_utc": START, "finished_utc": END,
            "stages": {
                name: {"run_id": "run-01", "head_sha": HEAD, "status": "passed",
                       "exit_code": 0, "argv": argv.copy(), "log_sha256": hashlib.sha256(stage_logs()[name]).hexdigest(),
                       **stage_window(name)}
                for name, argv in COMMANDS.items()
            },
        },
    }


def report(value):
    from test_pytest_inventory import inventory_kwargs

    return evaluate(value, expected_head=HEAD, expected_nautilus="2.0.0rc9", stage_logs=stage_logs(), **inventory_kwargs())


def test_complete_stage_metadata_is_still_untrusted():
    value = receipt()
    before = deepcopy(value)
    result = report(value)
    assert result["status"] == "REVIEW_UNTRUSTED_RECEIPT"
    assert result["issues"] == []
    assert result["merge_permitted"] is False
    assert result["e2e_independently_verified"] is False
    assert result["broker_execution_allowed"] is False
    assert value == before


@pytest.mark.parametrize("name", tuple(COMMANDS))
def test_missing_stage_blocks(name):
    value = receipt()
    del value["tests"]["stages"][name]
    result = report(value)
    assert result["status"] == "BLOCKED"
    assert f"STAGE_{name.upper()}_INVALID" in result["issues"]


@pytest.mark.parametrize(("field", "bad"), [
    ("exit_code", 1), ("exit_code", False), ("exit_code", None),
    ("status", "not_run"), ("head_sha", "d" * 40), ("run_id", "other"),
    ("log_sha256", "not-a-hash"), ("argv", []), ("argv", ["python", 1]),
    ("started_utc", "2026-11-29X12:00:00Z"),
    ("started_utc", "2026-11-29T11:59:59Z"),
    ("finished_utc", "2026-11-29T12:01:01Z"),
    ("finished_utc", START),
])
def test_stage_contradictions_block(field, bad):
    value = receipt()
    value["tests"]["stages"]["pytest"][field] = bad
    assert "STAGE_PYTEST_INVALID" in report(value)["issues"]


@pytest.mark.parametrize(("name", "argv"), [
    ("pytest", ["python", "-m", "pytest"]),
    ("pytest", ["python", "-m", "pytest", "-W", "error", "-k", "smoke"]),
    ("ruff", ["ruff", "check", "scripts"]),
    ("pip_check", ["python", "-m", "pip", "list"]),
])
def test_partial_or_wrong_gate_command_blocks(name, argv):
    value = receipt()
    value["tests"]["stages"][name]["argv"] = argv
    assert f"STAGE_{name.upper()}_INVALID" in report(value)["issues"]


def test_missing_run_id_blocks():
    value = receipt()
    del value["tests"]["run_id"]
    assert "RUN_ID_INVALID" in report(value)["issues"]


def test_equal_overall_window_blocks():
    value = receipt()
    value["tests"]["finished_utc"] = START
    assert "INVALID_UTC_TEST_WINDOW" in report(value)["issues"]
