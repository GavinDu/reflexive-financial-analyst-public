"""Receipt-gate integration with synthetic logs and real CLI execution."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from scripts.rfa_replit_receipt_gate import APP, REPO, REQUIRED_STAGES, evaluate

HEAD = "a" * 40
START = "2026-11-29T12:00:00Z"
END = "2026-11-29T12:01:00Z"


def fixture():
    from test_pytest_inventory import summary_fields
    from test_rfa_replit_stage_receipts import stage_window

    logs = {name: f"synthetic stage {name}\n".encode() for name in REQUIRED_STAGES}
    commands = {
        "pytest": ["python", "-m", "pytest", "-p", "scripts.rfa_pytest_inventory", "-W", "error"],
        "ruff": ["ruff", "check", "."],
        "pip_check": ["python", "-m", "pip", "check"],
    }
    receipt = {
        "replit": {
            "app_id": APP, "agent_model": "free agent model", "free_mode_verified": True,
            "no_charge_verified": True, "workspace_repo": REPO, "workspace_head": HEAD,
            "clean_checkout": True, "python": "3.13.5", "vectorbt": "1.2.1",
            "nautilus_trader": "2.0.0rc9",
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
                name: {"run_id": "run-01", "head_sha": HEAD, "status": "passed", "exit_code": 0,
                       "argv": commands.get(name, ["python", "synthetic.py"]),
                       "log_sha256": hashlib.sha256(raw).hexdigest(),
                       **stage_window(name)}
                for name, raw in logs.items()
            },
        },
    }
    return receipt, logs


def test_summary_without_bytes_blocked():
    receipt, _ = fixture()
    result = evaluate(receipt, expected_head=HEAD, expected_nautilus="2.0.0rc9")
    assert result["status"] == "BLOCKED"
    assert "STAGE_PYTEST_LOG_MISSING_OR_INVALID" in result["issues"]


def test_matching_bytes_only_allow_review():
    from test_pytest_inventory import inventory_kwargs

    receipt, logs = fixture()
    result = evaluate(receipt, expected_head=HEAD, expected_nautilus="2.0.0rc9", stage_logs=logs, **inventory_kwargs())
    assert result["status"] == "REVIEW_UNTRUSTED_RECEIPT"
    assert result["issues"] == []
    assert result["schema"] == 6
    assert not result["merge_permitted"]
    assert not result["e2e_independently_verified"]
    assert not result["broker_execution_allowed"]


def test_mutated_bytes_block():
    receipt, logs = fixture()
    logs["pytest"] += b"changed"
    result = evaluate(receipt, expected_head=HEAD, expected_nautilus="2.0.0rc9", stage_logs=logs)
    assert result["status"] == "BLOCKED"
    assert "STAGE_PYTEST_LOG_HASH_MISMATCH" in result["issues"]


def test_cli_bytes_required(tmp_path):
    from test_pytest_inventory import inventory_kwargs

    receipt, logs = fixture()
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    for key, content in inventory_kwargs().items():
        (tmp_path / f"{key}.json").write_text(content, encoding="utf-8")
    for name, raw in logs.items():
        (tmp_path / f"{name}.log").write_bytes(raw)
    script = Path(__file__).resolve().parents[1] / "scripts" / "rfa_replit_receipt_gate.py"
    command = [sys.executable, str(script), "--receipt", str(path), "--expected-head", HEAD,
               "--expected-nautilus", "2.0.0rc9", "--inventory", str(tmp_path / "inventory.json"),
               "--expected-inventory", str(tmp_path / "expected_inventory.json")]
    result = subprocess.run(command, capture_output=True, text=True, check=False, cwd=tmp_path)
    assert result.returncode == 1
    result = subprocess.run([*command, "--log-dir", str(tmp_path)], capture_output=True,
                            text=True, check=False, cwd=tmp_path)
    assert result.returncode == 3
    assert json.loads(result.stdout)["status"] == "REVIEW_UNTRUSTED_RECEIPT"
    (tmp_path / "pytest.log").write_bytes(b"changed")
    result = subprocess.run([*command, "--log-dir", str(tmp_path)], capture_output=True,
                            text=True, check=False, cwd=tmp_path)
    assert result.returncode == 1
    assert "STAGE_PYTEST_LOG_HASH_MISMATCH" in json.loads(result.stdout)["issues"]
