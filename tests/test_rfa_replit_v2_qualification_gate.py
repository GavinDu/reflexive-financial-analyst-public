"""Adversarial synthetic receipt tests, not Replit or native execution evidence."""
import json
from copy import deepcopy
from hashlib import sha256

import pytest
from test_rfa_replit_manifest_gate import complete_receipt, manifest

from scripts.rfa_replit_manifest_gate import git_blob_sha
from scripts.rfa_replit_v2_qualification_gate import COMMANDS, PINS, evaluate_v2

HEAD = "a" * 40
TREE = "d" * 40
MANIFEST = manifest().replace(b">=3.13,<3.14", b"==3.13.5").replace(
    b'"pandas==3.1.0"]', b'"pandas==3.1.0", "pgmpy==1.0.0"]')
REQUIREMENTS = b"pandas==3.1.0\npgmpy==1.0.0\n"


def fixture():
    receipt = complete_receipt("2.0.0rc9")
    logs = {name: ("synthetic " + name).encode()
            for name in (*COMMANDS, "source", "runtime")}
    for name, count in (("pytest", 100), ("nautilus", 2), ("comparison", 2)):
        logs[name] = f"{count} passed in 0.03s\n".encode()
    state = {"head": HEAD, "tree": TREE, "clean": True, "tracked_blobs_verified": 957}
    logs["source"] = json.dumps({"before": state, "after": state}).encode()
    logs["runtime"] = json.dumps(PINS).encode()
    receipt["tests"]["source_receipt_sha256"] = sha256(logs["source"]).hexdigest()
    stages = {name: {"argv": list(command), "exit_code": 0, "status": "REVIEW_ONLY",
                     "sha256": sha256(logs[name]).hexdigest()}
              for name, command in COMMANDS.items()}
    for index, name in enumerate(COMMANDS):
        stages[name].update(started_utc=f"2026-11-25T03:{2 * index:02d}:00Z",
                            finished_utc=f"2026-11-25T03:{2 * index + 1:02d}:00Z")
    for name, count in (("pytest", 100), ("nautilus", 2), ("comparison", 2)):
        stages[name].update(passed=count, failed=0, skipped=0, xfailed=0,
                            xpassed=0, deselected=0, warnings=0, errors=0)
    receipt["qualification_v2"] = {
        "schema": "rfa/replit-qualification/2", "head_before": HEAD,
        "head_after": HEAD, "tree_before": TREE, "tree_after": TREE,
        "manifest_blob": git_blob_sha(MANIFEST),
        "requirements_blob": git_blob_sha(REQUIREMENTS),
        "clean_before": True, "clean_after": True, "runtime": dict(PINS),
        "runtime_sha256": sha256(logs["runtime"]).hexdigest(), "stages": stages,
    }
    return receipt, logs


def run(receipt, logs, **overrides):
    args = {"expected_head": HEAD, "expected_tree": TREE, "manifest": MANIFEST,
                "expected_manifest_blob": git_blob_sha(MANIFEST),
                "requirements": REQUIREMENTS,
                "expected_requirements_blob": git_blob_sha(REQUIREMENTS), "logs": logs}
    return evaluate_v2(receipt, **(args | overrides))


def test_complete_local_bytes_are_review_only_and_do_not_mutate_inputs():
    receipt, logs = fixture()
    before = deepcopy(receipt)
    report = run(receipt, logs)
    assert report["status"] == "REVIEW_UNTRUSTED_RECEIPT"
    assert report["issues"] == []
    assert set(report["stage_status"].values()) == {"REVIEW_ONLY"}
    for key in ("merge_permitted", "e2e_independently_verified",
                "broker_execution_allowed", "log_execution_independently_authenticated",
                "free_mode_independently_verified",
                "manifest_mapping_independently_authenticated"):
        assert report[key] is False
    assert receipt == before


@pytest.mark.parametrize("key,value,issue", [
    ("tree_before", "e" * 40, "SOURCE_TREE_BEFORE"),
    ("tree_after", "e" * 40, "SOURCE_TREE_AFTER"),
    ("head_after", "e" * 40, "SOURCE_HEAD_AFTER"),
    ("clean_after", 1, "SOURCE_DIRTY_OR_UNVERIFIED"),
    ("requirements_blob", "e" * 40, "SOURCE_REQUIREMENTS_BLOB"),
    ("manifest_blob", "e" * 40, "SOURCE_MANIFEST_BLOB"),
])
def test_wrong_source_identity_blocks(key, value, issue):
    receipt, logs = fixture()
    receipt["qualification_v2"][key] = value
    report = run(receipt, logs)
    assert report["status"] == "BLOCKED"
    assert issue in report["issues"]


@pytest.mark.parametrize("stage", list(COMMANDS))
def test_each_stage_requires_unmodified_nonempty_log(stage):
    receipt, logs = fixture()
    logs[stage] += b"edited"
    report = run(receipt, logs)
    assert report["status"] == "BLOCKED"
    assert report["stage_status"][stage] == "BLOCKED"


@pytest.mark.parametrize("key,value", [
    ("argv", ["python", "-m", "pytest", "-k", "smoke"]),
    ("exit_code", False), ("exit_code", 1),
    ("skipped", 1), ("warnings", 1), ("passed", True), ("errors", 1),
])
def test_native_stage_refuses_filtered_command_or_adverse_result(key, value):
    receipt, logs = fixture()
    receipt["qualification_v2"]["stages"]["nautilus"][key] = value
    assert "STAGE_NAUTILUS" in run(receipt, logs)["issues"]


@pytest.mark.parametrize("key,value", [
    ("python", "3.13.6"), ("implementation", "pypy"), ("serial", False),
    ("nautilus_trader", "1.231.0"), ("pandas", "2.2.3"), ("pgmpy", "1.0.1"),
])
def test_exact_runtime_receipt(key, value):
    receipt, logs = fixture()
    receipt["qualification_v2"]["runtime"][key] = value
    assert "EXACT_RUNTIME_UNVERIFIED" in run(receipt, logs)["issues"]


@pytest.mark.parametrize("name,issue", [
    ("source", "SOURCE_RECEIPT_BYTES_MISMATCH"),
    ("runtime", "RUNTIME_RECEIPT_BYTES_MISMATCH"),
])
def test_raw_source_and_runtime_bytes_required(name, issue):
    receipt, logs = fixture()
    del logs[name]
    report = run(receipt, logs)
    assert issue in report["issues"]
    assert "EVIDENCE_INVENTORY_MISMATCH" in report["issues"]


def test_historical_receipt_cannot_satisfy_new_gate():
    receipt, logs = fixture()
    del receipt["qualification_v2"]
    assert run(receipt, logs)["status"] == "BLOCKED"


def test_operator_manifest_policy_cannot_be_weakened():
    receipt, logs = fixture()
    old = MANIFEST.replace(b"==3.13.5", b">=3.13,<3.14")
    with pytest.raises(ValueError, match="exact runtime"):
        run(receipt, logs, manifest=old, expected_manifest_blob=git_blob_sha(old))
    with pytest.raises(ValueError, match="requirements blob"):
        run(receipt, logs, requirements=REQUIREMENTS + b"changed")


@pytest.mark.parametrize("name", ["pytest", "nautilus", "comparison"])
def test_hashed_but_contradictory_pytest_log_blocks(name):
    receipt, logs = fixture()
    logs[name] = b"4 passed, 1 skipped in 0.03s\n"
    receipt["qualification_v2"]["stages"][name]["sha256"] = sha256(logs[name]).hexdigest()
    report = run(receipt, logs)
    assert report["status"] == "BLOCKED"
    assert report["stage_status"][name] == "BLOCKED"


def test_collector_blocker_cannot_be_hidden_by_zero_exit():
    receipt, logs = fixture()
    receipt["qualification_v2"]["stages"]["ruff"]["status"] = "BLOCKED"
    assert run(receipt, logs)["stage_status"]["ruff"] == "BLOCKED"


def test_legacy_and_v2_test_counts_cannot_disagree():
    receipt, logs = fixture()
    receipt["tests"]["pytest"]["passed"] = 99
    assert run(receipt, logs)["stage_status"]["pytest"] == "BLOCKED"


@pytest.mark.parametrize("field,value", [
    ("head", "e" * 40), ("tree", "e" * 40), ("clean", False),
    ("tracked_blobs_verified", 0), ("tracked_blobs_verified", 958),
])
def test_hash_matched_source_witness_cannot_contradict_receipt(field, value):
    receipt, logs = fixture()
    source = json.loads(logs["source"])
    source["after"][field] = value
    logs["source"] = json.dumps(source).encode()
    receipt["tests"]["source_receipt_sha256"] = sha256(logs["source"]).hexdigest()
    report = run(receipt, logs)
    assert report["status"] == "BLOCKED"
    assert "SOURCE_RECEIPT_CONTENT_MISMATCH" in report["issues"]


@pytest.mark.parametrize("field,value", [
    ("nautilus_trader", "1.231.0"), ("serial", False), ("python", "3.13.6"),
])
def test_hash_matched_runtime_witness_cannot_contradict_receipt(field, value):
    receipt, logs = fixture()
    logs["runtime"] = json.dumps(PINS | {field: value}).encode()
    receipt["qualification_v2"]["runtime_sha256"] = sha256(logs["runtime"]).hexdigest()
    report = run(receipt, logs)
    assert report["status"] == "BLOCKED"
    assert "RUNTIME_RECEIPT_CONTENT_MISMATCH" in report["issues"]


@pytest.mark.parametrize("stage,key,value", [
    ("install", "started_utc", None),
    ("install", "started_utc", "2026-11-25T02:59:59Z"),
    ("install", "finished_utc", "2026-11-25T02:59:59Z"),
    ("pgmpy_repair", "started_utc", "2026-11-25T03:00:59Z"),
    ("ruff", "finished_utc", "2026-11-25T04:00:01Z"),
    ("pytest", "started_utc", "2026-11-25T03:10:00"),
    ("comparison", "finished_utc", "2026-11-25T03:15:00+01:00"),
    ("ruff", "finished_utc", "2026-11-25T03:17:00.0000001Z"),
])
def test_stage_chronology_must_match_serial_collector_window(stage, key, value):
    receipt, logs = fixture()
    receipt["qualification_v2"]["stages"][stage][key] = value
    report = run(receipt, logs)
    assert report["status"] == "BLOCKED"
    assert report["stage_status"][stage] == "BLOCKED"
    assert "STAGE_" + stage.upper() + "_TIME_WINDOW" in report["issues"]


def test_touching_stage_boundaries_are_permitted():
    receipt, logs = fixture()
    stages = receipt["qualification_v2"]["stages"]
    stages["pgmpy_repair"]["started_utc"] = stages["install"]["finished_utc"]
    assert run(receipt, logs)["status"] == "REVIEW_UNTRUSTED_RECEIPT"
