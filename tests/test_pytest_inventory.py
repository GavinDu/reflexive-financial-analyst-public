"""Synthetic inventory fixtures; never evidence of real native execution."""
import hashlib
import json
from copy import deepcopy

import pytest

from scripts.rfa_replit_receipt_gate import evaluate

HEAD = "a" * 40
RUN = "run-01"
NODEIDS = [f"tests/test_example.py::test_case[{i}]" for i in range(120)]


def inventory_kwargs():
    expected = {"head_sha": HEAD, "nodeids": NODEIDS}
    actual = {
        "head_sha": HEAD, "run_id": RUN, "collected": NODEIDS,
        "collection_completed": True, "collection_failures": 0, "deselected": 0, "exit_code": 0,
        "executed": [
            {"nodeid": node, "outcome": "passed", "phases": [
                {"when": phase, "outcome": "passed", "wasxfail": False}
                for phase in ("setup", "call", "teardown")
            ]} for node in NODEIDS
        ],
    }
    return {"inventory": json.dumps(actual), "expected_inventory": json.dumps(expected)}


def summary_fields():
    return {
        "collected": 120, "executed": 120, "errors": 0, "xpassed": 0,
        "inventory_sha256": hashlib.sha256(inventory_kwargs()["inventory"].encode()).hexdigest(),
    }


def test_missing_inventory_blocks_even_with_matching_logs():
    from test_rfa_replit_stage_receipts import receipt, stage_logs

    result = evaluate(receipt(), expected_head=HEAD, expected_nautilus="2.0.0rc9", stage_logs=stage_logs())
    assert result["status"] == "BLOCKED"
    assert "PYTEST_INVENTORY_MISSING_OR_INVALID" in result["issues"]


def run_case(change_actual=None, change_expected=None, change_summary=None):
    from test_rfa_replit_stage_receipts import receipt, stage_logs

    value = receipt()
    data = inventory_kwargs()
    actual = json.loads(data["inventory"])
    expected = json.loads(data["expected_inventory"])
    if change_actual is not None:
        change_actual(actual)
    if change_expected is not None:
        change_expected(expected)
    data = {"inventory": json.dumps(actual), "expected_inventory": json.dumps(expected)}
    summary = value["tests"]["pytest"]
    summary["inventory_sha256"] = hashlib.sha256(data["inventory"].encode()).hexdigest()
    if change_summary is not None:
        change_summary(summary)
    before = deepcopy(value)
    result = evaluate(value, expected_head=HEAD, expected_nautilus="2.0.0rc9", stage_logs=stage_logs(), **data)
    assert value == before
    assert not result["merge_permitted"]
    assert not result["e2e_independently_verified"]
    return result


def test_complete_inventory_still_untrusted():
    result = run_case()
    assert result["status"] == "REVIEW_UNTRUSTED_RECEIPT"
    assert result["issues"] == []


@pytest.mark.parametrize(("field", "replacement"), [
    ("collected", NODEIDS[:-1]),
    ("collected", [*NODEIDS[:-1], "tests/other.py::test_other"]),
    ("executed", [{"nodeid": node, "outcome": "passed"} for node in NODEIDS[:-1]]),
])
def test_partial_or_substituted_inventory(field, replacement):
    result = run_case(change_actual=lambda data: data.update({field: replacement}))
    assert "PYTEST_INVENTORY_COVERAGE_MISMATCH" in result["issues"]


def test_consistently_reduced_suite_still_blocked():
    def partial(data):
        data["collected"].pop()
        data["executed"].pop()

    result = run_case(change_actual=partial, change_summary=lambda s: s.update(collected=119, executed=119, passed=119))
    assert "PYTEST_INVENTORY_COVERAGE_MISMATCH" in result["issues"]


@pytest.mark.parametrize("node", [NODEIDS[0], "", "\x00bad", None, 17])
def test_duplicate_or_invalid_nodeid(node):
    result = run_case(change_actual=lambda data: data["collected"].__setitem__(-1, node))
    assert "PYTEST_INVENTORY_NODEIDS_INVALID" in result["issues"]


@pytest.mark.parametrize("outcome", ["skipped", "failed", "xfailed", "xpassed", "error", None])
def test_nonpassing_outcome(outcome):
    result = run_case(change_actual=lambda data: data["executed"][0].update(outcome=outcome))
    assert "PYTEST_INVENTORY_NONPASS_OUTCOME" in result["issues"]


@pytest.mark.parametrize(("field", "value"), [("collected", 119), ("executed", True), ("passed", 121), ("errors", False), ("xpassed", 1)])
def test_counter_mismatch(field, value):
    result = run_case(change_summary=lambda summary: summary.update({field: value}))
    assert "PYTEST_INVENTORY_COUNTER_MISMATCH" in result["issues"]


def test_stale_expected_manifest():
    result = run_case(change_expected=lambda data: data.update(head_sha="b" * 40))
    assert "PYTEST_INVENTORY_IDENTITY_MISMATCH" in result["issues"]


def test_wrong_run_id():
    result = run_case(change_actual=lambda data: data.update(run_id="other"))
    assert "PYTEST_INVENTORY_IDENTITY_MISMATCH" in result["issues"]


def test_digest_mismatch():
    result = run_case(change_summary=lambda summary: summary.update(inventory_sha256="0" * 64))
    assert "PYTEST_INVENTORY_HASH_MISMATCH" in result["issues"]


@pytest.mark.parametrize("invalid", ["{", '{"head_sha":"x","head_sha":"y"}', "NaN", pytest.param("x" * (4 * 1024 * 1024 + 1), id="oversized-inventory")])
def test_malformed_or_oversized_artifact(invalid):
    from test_rfa_replit_stage_receipts import receipt, stage_logs

    result = evaluate(receipt(), expected_head=HEAD, expected_nautilus="2.0.0rc9", stage_logs=stage_logs(),
                      inventory=invalid, expected_inventory=inventory_kwargs()["expected_inventory"])
    assert "PYTEST_INVENTORY_MISSING_OR_INVALID" in result["issues"]


def test_duplicate_executed_node():
    result = run_case(change_actual=lambda data: data["executed"].__setitem__(-1, data["executed"][0]))
    assert "PYTEST_INVENTORY_NODEIDS_INVALID" in result["issues"]


def test_missing_expected_manifest():
    from test_rfa_replit_stage_receipts import receipt, stage_logs

    result = evaluate(receipt(), expected_head=HEAD, expected_nautilus="2.0.0rc9", stage_logs=stage_logs(),
                      inventory=inventory_kwargs()["inventory"])
    assert "PYTEST_INVENTORY_MISSING_OR_INVALID" in result["issues"]


def test_inventory_reader_closes_fd_on_stream_failure(tmp_path, monkeypatch):
    import os

    from scripts.rfa_replit_receipt_gate import read_receipt

    path = tmp_path / "inventory.json"
    path.write_text("{}", encoding="utf-8")
    opened = []

    def fail(fd, *args, **kwargs):
        opened.append(fd)
        raise OSError("synthetic stream error")

    monkeypatch.setattr(os, "fdopen", fail)
    with pytest.raises(OSError, match="synthetic stream error"):
        read_receipt(path)
    assert len(opened) == 1
    with pytest.raises(OSError):
        os.fstat(opened[0])


def test_inventory_reader_rejects_hardlink(tmp_path):
    import os

    from scripts.rfa_replit_receipt_gate import read_receipt

    path = tmp_path / "inventory.json"
    path.write_text("{}", encoding="utf-8")
    os.link(path, tmp_path / "alias.json")
    with pytest.raises(ValueError, match="singly linked"):
        read_receipt(path)
