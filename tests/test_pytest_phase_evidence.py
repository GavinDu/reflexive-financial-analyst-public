"""Real child pytest runs and adversarial phase validation (no native engines)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.pytest_phase_evidence import phase_issues, phases_passed

ROOT = Path(__file__).resolve().parents[1]
HEAD = "a" * 40


def run_child(tmp_path, source, *args, existing=False):
    # A child process under a workspace temp directory must not inherit
    # the parent project's pytest root/configuration or its node-ID prefix.
    config = tmp_path / "pytest.ini"
    if not config.exists():
        config.write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "test_sample.py").write_text(source, encoding="utf-8")
    output = tmp_path / "inventory.json"
    if existing:
        output.write_text("sentinel", encoding="utf-8")
    env = dict(os.environ)
    env.pop("PYTEST_ADDOPTS", None)
    env.pop("PYTEST_PLUGINS", None)
    env.update(PYTHONPATH=str(ROOT), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               RFA_INVENTORY_HEAD=HEAD, RFA_INVENTORY_RUN_ID="run-1",
               RFA_INVENTORY_OUTPUT=str(output))
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "scripts.rfa_pytest_inventory", "-W", "error", "-q", *args],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=False, timeout=30,
    )
    return result, output


def test_real_parametrized_run(tmp_path):
    result, path = run_child(tmp_path, 'import pytest\n@pytest.mark.parametrize("x", [1, 2])\ndef test_ok(x): assert x > 0\n')
    assert result.returncode == 0, result.stderr
    data = json.loads(path.read_bytes())
    assert data["head_sha"] == HEAD
    assert data["run_id"] == "run-1"
    assert len(data["collected"]) == 2
    assert {r["nodeid"] for r in data["executed"]} == set(data["collected"])
    assert phase_issues(data, data["executed"]) == []
    assert all(r["outcome"] == "passed" for r in data["executed"])


@pytest.mark.parametrize("source, expected_phase", [
    ("def test_bad(): assert False\n", "call"),
    ("import pytest\n@pytest.fixture\ndef fail(): raise RuntimeError('setup')\ndef test_bad(fail): pass\n", "setup"),
    ("import pytest\n@pytest.fixture\ndef fail():\n    yield\n    raise RuntimeError('teardown')\ndef test_bad(fail): pass\n", "teardown"),
    ("import pytest\n@pytest.mark.skip\ndef test_bad(): pass\n", "setup"),
    ("import pytest\n@pytest.mark.xfail\ndef test_bad(): assert False\n", "call"),
    ("import pytest\n@pytest.mark.xfail\ndef test_bad(): pass\n", "call"),
])
def test_real_adverse_phases(tmp_path, source, expected_phase):
    _, path = run_child(tmp_path, source)
    data = json.loads(path.read_bytes())
    record = data["executed"][0]
    assert record["outcome"] == "nonpass"
    assert any(p["when"] == expected_phase and (p["outcome"] != "passed" or p["wasxfail"])
               for p in record["phases"])
    assert "PYTEST_INVENTORY_PHASES_NOT_CLEAN" in phase_issues(data, data["executed"])


def test_real_deselection(tmp_path):
    result, path = run_child(tmp_path, "def test_keep(): pass\ndef test_drop(): pass\n", "-k", "keep")
    assert result.returncode == 0
    data = json.loads(path.read_bytes())
    assert data["deselected"] == 1
    assert "PYTEST_INVENTORY_SESSION_NOT_CLEAN" in phase_issues(data, data["executed"])


def test_real_collection_error(tmp_path):
    result, path = run_child(tmp_path, "def test_bad(:\n")
    assert result.returncode != 0
    data = json.loads(path.read_bytes())
    assert data["collection_failures"] > 0
    assert "PYTEST_INVENTORY_SESSION_NOT_CLEAN" in phase_issues(data, data["executed"])


def test_existing_artifact_not_overwritten(tmp_path):
    result, path = run_child(tmp_path, "def test_ok(): pass\n", existing=True)
    assert result.returncode != 0
    assert path.read_text(encoding="utf-8") == "sentinel"


def test_collection_only_not_execution(tmp_path):
    result, path = run_child(tmp_path, "def test_ok(): pass\n", "--collect-only")
    assert result.returncode != 0
    assert not path.exists()


def good_phases():
    return [{"when": name, "outcome": "passed", "wasxfail": False}
            for name in ("setup", "call", "teardown")]


@pytest.mark.parametrize("kind", ["missing", "duplicate", "reordered", "xfail", "missing_xfail", "fake_bool", "failed"])
def test_forged_phase_records(kind):
    phases = good_phases()
    if kind == "missing":
        phases.pop()
    elif kind == "duplicate":
        phases.append(phases[0])
    elif kind == "reordered":
        phases.reverse()
    elif kind == "xfail":
        phases[1]["wasxfail"] = True
    elif kind == "missing_xfail":
        del phases[1]["wasxfail"]
    elif kind == "fake_bool":
        phases[1]["wasxfail"] = 0
    else:
        phases[2]["outcome"] = "failed"
    assert not phases_passed(phases)
    assert "PYTEST_INVENTORY_PHASES_NOT_CLEAN" in phase_issues(
        {"collection_completed": True, "collection_failures": 0, "deselected": 0, "exit_code": 0},
        [{"outcome": "passed", "phases": phases}],
    )


@pytest.mark.parametrize("field, value", [("exit_code", False), ("exit_code", 1), ("collection_completed", 1), ("collection_failures", 1), ("deselected", 1)])
def test_unclean_session(field, value):
    data = {"collection_completed": True, "collection_failures": 0, "deselected": 0, "exit_code": 0}
    data[field] = value
    assert "PYTEST_INVENTORY_SESSION_NOT_CLEAN" in phase_issues(data, [{"phases": good_phases()}])


def test_gate_rejects_summary_only_and_teardown_failure(tmp_path):
    import hashlib

    from scripts.rfa_replit_receipt_gate import _inventory_issues

    result, path = run_child(tmp_path, "def test_ok(): pass\n")
    assert result.returncode == 0
    data = json.loads(path.read_bytes())
    expected = json.dumps({"head_sha": HEAD, "nodeids": ["test_sample.py::test_ok"]})

    def check(actual):
        inventory = json.dumps(actual)
        tests = {"run_id": "run-1", "pytest": {
            "inventory_sha256": hashlib.sha256(inventory.encode()).hexdigest(),
            "collected": 1, "executed": 1, "passed": 1, "errors": 0, "xpassed": 0,
        }}
        return _inventory_issues(tests, HEAD, inventory, expected)

    assert check(data) == []
    data["executed"][0]["phases"][2]["outcome"] = "failed"
    assert "PYTEST_INVENTORY_PHASES_NOT_CLEAN" in check(data)
    del data["executed"][0]["phases"]
    assert "PYTEST_INVENTORY_PHASES_NOT_CLEAN" in check(data)


def test_gate_canonical_command_loads_recorder():
    from scripts.rfa_replit_receipt_gate import GATE_COMMANDS

    assert GATE_COMMANDS["pytest"] == ["python", "-m", "pytest", "-p", "scripts.rfa_pytest_inventory", "-W", "error"]


def test_full_gate_with_real_child_inventory(tmp_path):
    import hashlib

    from scripts.rfa_replit_receipt_gate import APP, GATE_COMMANDS, REPO, REQUIRED_STAGES, evaluate

    result, path = run_child(tmp_path, "def test_ok(): pass\n")
    assert result.returncode == 0
    inventory = path.read_text(encoding="utf-8")
    expected = json.dumps({"head_sha": HEAD, "nodeids": ["test_sample.py::test_ok"]})
    logs = {name: name.encode() for name in REQUIRED_STAGES}
    start = "2026-11-29T12:00:00Z"
    install_end = "2026-11-29T12:00:10Z"
    check_end = "2026-11-29T12:00:20Z"
    end = "2026-11-29T12:01:00Z"
    stages = {}
    for name in REQUIRED_STAGES:
        begin, finish = {
            "dependency_install": (start, install_end), "pip_check": (install_end, check_end),
        }.get(name, (check_end, end))
        stages[name] = {"head_sha": HEAD, "run_id": "run-1", "status": "passed", "exit_code": 0,
                        "started_utc": begin, "finished_utc": finish,
                        "argv": GATE_COMMANDS.get(name, ["synthetic"]),
                        "log_sha256": hashlib.sha256(logs[name]).hexdigest()}
    native = {"status": "passed", "executed": 1, "actual_import": True}
    receipt = {
        "replit": {"app_id": APP, "agent_model": "free agent model", "free_mode_verified": True,
                   "no_charge_verified": True, "workspace_repo": REPO, "workspace_head": HEAD,
                   "clean_checkout": True, "python": "3.13.5", "vectorbt": "1.2.1", "nautilus_trader": "2.0.0rc9"},
        "tests": {"head_sha": HEAD, "run_id": "run-1", "executed_locally": True,
                  "source_receipt_sha256": "b" * 64, "started_utc": start, "finished_utc": end,
                  "stages": stages, "ruff": {"status": "passed", "executed": True},
                  "vectorbt_native": native, "nautilus_native": native,
                  "pytest": {"status": "passed", "passed": 1, "collected": 1, "executed": 1,
                             "failed": 0, "skipped": 0, "xfailed": 0, "deselected": 0, "warnings": 0,
                             "errors": 0, "xpassed": 0, "inventory_sha256": hashlib.sha256(inventory.encode()).hexdigest()}},
    }
    def check():
        return evaluate(receipt, expected_head=HEAD, expected_nautilus="2.0.0rc9", stage_logs=logs,
                        inventory=inventory, expected_inventory=expected)

    report = check()
    assert report["schema"] == 6
    assert report["issues"] == []
    assert report["status"] == "REVIEW_UNTRUSTED_RECEIPT"
    assert not report["merge_permitted"]
    assert not report["e2e_independently_verified"]
    assert not report["broker_execution_allowed"]
    stages["pytest"]["argv"] = ["python", "-m", "pytest", "-W", "error"]
    assert "STAGE_PYTEST_INVALID" in check()["issues"]


def test_nested_workspace_execution_uses_child_root(tmp_path):
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    child = tmp_path / "workspace" / "nested" / "child"
    child.mkdir(parents=True)
    result, path = run_child(child, "def test_ok(): pass\n")
    assert result.returncode == 0, result.stdout + result.stderr
    data = json.loads(path.read_bytes())
    assert data["collected"] == ["test_sample.py::test_ok"]
    assert [record["nodeid"] for record in data["executed"]] == data["collected"]
