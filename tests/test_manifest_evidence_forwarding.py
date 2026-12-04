"""Real manifest admission API and CLI, with synthetic stage evidence."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.rfa_replit_manifest_gate import evaluate_from_manifest, git_blob_sha
from scripts.rfa_replit_receipt_gate import APP, GATE_COMMANDS, REPO, REQUIRED_STAGES

HEAD = "a" * 40
ROOT = Path(__file__).resolve().parents[1]


def bundle(pin="2.0.0rc9"):
    manifest = f'''[project]
name = "reflexive-financial-analyst"
requires-python = "==3.13.5"
[project.optional-dependencies]
nautilus = ["nautilus_trader=={pin}"]
vectorbt = ["vectorbt==1.2.1"]
backtest_engines = ["nautilus_trader=={pin}", "vectorbt==1.2.1"]
'''.encode()
    node = "tests/test_example.py::test_ok"
    actual = {"head_sha": HEAD, "run_id": "run-1", "collected": [node],
              "collection_completed": True, "collection_failures": 0, "deselected": 0,
              "exit_code": 0, "executed": [{"nodeid": node, "outcome": "passed", "phases": [
                  {"when": name, "outcome": "passed", "wasxfail": False}
                  for name in ("setup", "call", "teardown")]}]}
    inventory = json.dumps(actual)
    expected = json.dumps({"head_sha": HEAD, "nodeids": [node]})
    logs = {name: name.encode() for name in REQUIRED_STAGES}
    start, install_end, check_end, end = [f"2026-11-29T12:00:{s}Z" for s in ("00", "10", "20", "30")]
    stages = {}
    for name in REQUIRED_STAGES:
        begin, finish = {"dependency_install": (start, install_end),
                         "pip_check": (install_end, check_end)}.get(name, (check_end, end))
        stages[name] = {"head_sha": HEAD, "run_id": "run-1", "status": "passed", "exit_code": 0,
                        "started_utc": begin, "finished_utc": finish,
                        "argv": GATE_COMMANDS.get(name, ["synthetic"]),
                        "log_sha256": hashlib.sha256(logs[name]).hexdigest()}
    native = {"status": "passed", "executed": 1, "actual_import": True}
    receipt = {
        "replit": {"app_id": APP, "agent_model": "free agent model", "free_mode_verified": True,
                   "no_charge_verified": True, "workspace_repo": REPO, "workspace_head": HEAD,
                   "clean_checkout": True, "python": "3.13.5", "vectorbt": "1.2.1", "nautilus_trader": pin},
        "tests": {"head_sha": HEAD, "run_id": "run-1", "executed_locally": True,
                  "source_receipt_sha256": "b" * 64, "started_utc": start, "finished_utc": end,
                  "stages": stages, "ruff": {"status": "passed", "executed": True},
                  "vectorbt_native": native, "nautilus_native": native,
                  "pytest": {"status": "passed", "passed": 1, "collected": 1, "executed": 1,
                             "failed": 0, "skipped": 0, "xfailed": 0, "deselected": 0, "warnings": 0,
                             "errors": 0, "xpassed": 0, "inventory_sha256": hashlib.sha256(inventory.encode()).hexdigest()}},
    }
    return receipt, manifest, {"stage_logs": logs, "inventory": inventory, "expected_inventory": expected}


def write_evidence(tmp_path, evidence):
    for name, raw in evidence["stage_logs"].items():
        (tmp_path / f"{name}.log").write_bytes(raw)
    for name in ("inventory", "expected_inventory"):
        (tmp_path / f"{name}.json").write_text(evidence[name], encoding="utf-8")
    return ["--log-dir", str(tmp_path), "--inventory", str(tmp_path / "inventory.json"),
            "--expected-inventory", str(tmp_path / "expected_inventory.json")]


def check(receipt, manifest, **evidence):
    return evaluate_from_manifest(receipt, manifest, expected_head=HEAD, manifest_head=HEAD,
                                  expected_blob=git_blob_sha(manifest), **evidence)


@pytest.mark.parametrize("pin", ["1.231.0", "2.0.0rc9"])
def test_complete_manifest_receipt_is_review_only(pin):
    receipt, manifest, evidence = bundle(pin)
    report = check(receipt, manifest, **evidence)
    assert report["status"] == "REVIEW_UNTRUSTED_RECEIPT"
    assert report["issues"] == []
    assert report["expected_nautilus"] == pin
    assert report["target_manifest_blob"] == git_blob_sha(manifest)
    assert report["manifest_mapping_independently_authenticated"] is False
    assert not report["merge_permitted"]
    assert not report["e2e_independently_verified"]
    assert not report["broker_execution_allowed"]


@pytest.mark.parametrize("missing", ["stage_logs", "inventory", "expected_inventory"])
def test_missing_evidence_blocks(missing):
    receipt, manifest, evidence = bundle()
    del evidence[missing]
    report = check(receipt, manifest, **evidence)
    assert report["status"] == "BLOCKED"


def test_wrong_manifest_selected_pin_blocks():
    receipt, manifest, evidence = bundle()
    receipt["replit"]["nautilus_trader"] = "1.231.0"
    assert "NATIVE_DISTRIBUTION_PINS_UNVERIFIED" in check(receipt, manifest, **evidence)["issues"]


def test_tampered_log_blocks():
    receipt, manifest, evidence = bundle()
    evidence["stage_logs"]["pytest"] += b"changed"
    assert "STAGE_PYTEST_LOG_HASH_MISMATCH" in check(receipt, manifest, **evidence)["issues"]


def test_tampered_inventory_blocks():
    receipt, manifest, evidence = bundle()
    evidence["inventory"] += " "
    assert "PYTEST_INVENTORY_HASH_MISMATCH" in check(receipt, manifest, **evidence)["issues"]


@pytest.mark.parametrize("module_mode", [False, True])
def test_cli_full_bundle(tmp_path, module_mode):
    receipt, manifest, evidence = bundle()
    (tmp_path / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
    (tmp_path / "manifest.toml").write_bytes(manifest)
    for name, raw in evidence["stage_logs"].items():
        (tmp_path / f"{name}.log").write_bytes(raw)
    for name in ("inventory", "expected_inventory"):
        (tmp_path / f"{name}.json").write_text(evidence[name], encoding="utf-8")
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    entry = ["-m", "scripts.rfa_replit_manifest_gate"] if module_mode else [str(ROOT / "scripts/rfa_replit_manifest_gate.py")]
    args = [sys.executable, *entry, "--receipt", str(tmp_path / "receipt.json"),
            "--manifest", str(tmp_path / "manifest.toml"), "--expected-head", HEAD,
            "--manifest-head", HEAD, "--expected-blob", git_blob_sha(manifest)]
    extra = ["--log-dir", str(tmp_path), "--inventory", str(tmp_path / "inventory.json"),
             "--expected-inventory", str(tmp_path / "expected_inventory.json")]

    def run(options):
        return subprocess.run([*args, *options], cwd=ROOT if module_mode else tmp_path,
                              env=env, capture_output=True, text=True, check=False, timeout=10)

    incomplete = run([])
    assert incomplete.returncode == 1, incomplete.stderr
    assert json.loads(incomplete.stdout)["status"] == "BLOCKED"
    complete = run(extra)
    assert complete.returncode == 3, complete.stderr
    assert json.loads(complete.stdout)["status"] == "REVIEW_UNTRUSTED_RECEIPT"
    (tmp_path / "pytest.log").write_bytes(b"changed")
    rejected = run(extra)
    assert rejected.returncode == 1, rejected.stderr
    assert "STAGE_PYTEST_LOG_HASH_MISMATCH" in json.loads(rejected.stdout)["issues"]
