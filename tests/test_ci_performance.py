"""Tests for the CI performance receipt helper."""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "ci" / "performance.py"
SPEC = importlib.util.spec_from_file_location("rfa_ci_performance", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
PERFORMANCE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PERFORMANCE)


def test_run_phase_records_command_duration_and_exit_code(tmp_path, monkeypatch):
    receipt = tmp_path / "performance.jsonl"
    monkeypatch.setattr(PERFORMANCE, "_metadata", lambda root: {"schema": "test"})
    monkeypatch.setattr(
        PERFORMANCE.subprocess,
        "run",
        lambda command, cwd, check: subprocess.CompletedProcess(command, 7),
    )

    exit_code = PERFORMANCE.run_phase(
        receipt,
        "deliberate-failure",
        ["--", "python", "-c", "pass"],
        tmp_path,
    )

    record = json.loads(receipt.read_text(encoding="utf-8"))
    assert exit_code == 7
    assert record["phase"] == "deliberate-failure"
    assert record["command"] == "python -c pass"
    assert record["exit_code"] == 7
    assert record["duration_seconds"] >= 0


def test_summary_binds_phases_to_exact_run_and_writes_step_summary(
    tmp_path, monkeypatch
):
    receipt = tmp_path / "performance.jsonl"
    output = tmp_path / "summary.json"
    step_summary = tmp_path / "step-summary.md"
    records = [
        {
            "repository": "GavinDu/reflexive-financial-analyst-public",
            "run_id": "123",
            "run_attempt": "2",
            "tested_sha": "a" * 40,
            "tested_branch": "feature/perf",
            "runner_os": "Linux",
            "runner_arch": "X64",
            "python_version": "3.13.18",
            "pyproject_sha256": "b" * 64,
            "phase": "pip-install",
            "duration_seconds": 12.5,
            "exit_code": 0,
        },
        {
            "repository": "GavinDu/reflexive-financial-analyst-public",
            "run_id": "123",
            "run_attempt": "2",
            "tested_sha": "a" * 40,
            "tested_branch": "feature/perf",
            "runner_os": "Linux",
            "runner_arch": "X64",
            "python_version": "3.13.18",
            "pyproject_sha256": "b" * 64,
            "phase": "pytest",
            "duration_seconds": 4.25,
            "exit_code": 0,
        },
    ]
    receipt.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(step_summary))

    result = PERFORMANCE.write_summary(receipt, output)

    persisted = json.loads(output.read_text(encoding="utf-8"))
    assert result == persisted
    assert result["tested_sha"] == "a" * 40
    assert result["run_attempt"] == "2"
    assert result["sum_of_phase_seconds"] == 16.75
    assert result["all_phases_succeeded"] is True
    assert [phase["phase"] for phase in result["phases"]] == [
        "pip-install",
        "pytest",
    ]
    assert "RFA CI performance receipt" in step_summary.read_text(encoding="utf-8")
