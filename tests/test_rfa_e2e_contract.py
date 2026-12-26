"""Unit tests for deterministic E2E fixtures, archives and qualification receipts."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from reflexive.research.backtest import backtest
from rfa.e2e.archive import create_archive, verify_archive
from rfa.e2e.fixtures import build_fixture, canonical_fixture_sha256, validate_fixture
from rfa.e2e.qualification import (
    MAX_WORKFLOW_ATTEMPTS,
    qualify_receipt,
    receipt_from_github,
)
from rfa.e2e.runner import (
    _archive_evidence,
    _offline_env,
    _run_streaming,
    _write_operations_bundle,
    _write_run_receipt,
)
from rfa.operations.observability import verify_run_receipt

SHA = "a" * 40


def _valid_receipt() -> dict:
    jobs = []
    for number, name in enumerate(("core-e2e", "ruff"), start=1):
        jobs.append(
            {
                "id": number,
                "name": name,
                "required": True,
                "status": "completed",
                "conclusion": "success",
                "steps": [
                    {
                        "number": 1,
                        "name": "Run required check",
                        "status": "completed",
                        "conclusion": "success",
                    }
                ],
            }
        )
    return {
        "repository": "example/rfa",
        "branch": "main",
        "head_sha": SHA,
        "checkout_sha": SHA,
        "workflow_id": 12,
        "run_id": 34,
        "attempt": 1,
        "event": "push",
        "workflow_sha": "b" * 40,
        "workflow_path": ".github/workflows/tests.yml",
        "required_jobs": ["core-e2e", "ruff"],
        "optional_jobs": [],
        "pagination": {
            "complete": True,
            "reported_total": 2,
            "retrieved_total": 2,
            "page_count": 1,
        },
        "jobs": jobs,
    }


def test_offline_guard_blocks_python_network_transports() -> None:
    code = """
import socket
import urllib.request
from rfa.e2e.offline import install_offline_network_guard

install_offline_network_guard()
attempts = (
    lambda: socket.create_connection(("127.0.0.1", 9)),
    lambda: socket.getaddrinfo("example.invalid", 443),
    lambda: urllib.request.urlopen("https://example.invalid"),
    lambda: socket.socket().connect_ex(("127.0.0.1", 9)),
)
for attempt in attempts:
    try:
        attempt()
    except RuntimeError as exc:
        assert "blocked network access" in str(exc)
    else:
        raise AssertionError("offline guard allowed a network operation")
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_fixture_repeats_canonical_hash_and_obeys_risk_bounds() -> None:
    first = build_fixture()
    second = build_fixture()
    assert canonical_fixture_sha256(first) == canonical_fixture_sha256(second)
    validate_fixture(first)
    assert (first.weights.abs().sum(axis=1) <= 1.0 + 1e-12).all()
    assert first.close.columns.tolist() == ["SYN_EQ_A", "SYN_BOND_B", "SYN_GOLD_C"]


def test_fixture_golden_outputs_and_backtest_are_reproducible() -> None:
    first = build_fixture()
    second = build_fixture()
    assert first.expected_outputs is not None
    assert first.expected_outputs == second.expected_outputs
    assert first.numerical_tolerances == second.numerical_tolerances
    first_result = backtest(first.close, first.weights, cost_bps=0.0)
    second_result = backtest(second.close, second.weights, cost_bps=0.0)
    assert first_result["equity"].equals(second_result["equity"])
    final_equity = float(first_result["equity"].iloc[-1])
    assert (
        abs(final_equity - first.expected_outputs["final_equity"])
        <= (first.numerical_tolerances["final_equity"])
    )


def test_fixture_rejects_misaligned_timestamp_and_invalid_weights() -> None:
    fixture = build_fixture()
    fixture.weights.index = fixture.weights.index.shift(1, freq="B")
    with pytest.raises(ValueError, match="timestamps"):
        validate_fixture(fixture)

    fixture = build_fixture()
    fixture.weights.iloc[:, 0] = 1.5
    with pytest.raises(ValueError, match="weights"):
        validate_fixture(fixture)


def test_fixture_rejects_empty_data_missing_factors_and_nonfinite_values() -> None:
    fixture = build_fixture()
    with pytest.raises(ValueError, match="non-empty"):
        validate_fixture(replace(fixture, close=fixture.close.iloc[:0]))
    with pytest.raises(ValueError, match="required synthetic factors"):
        validate_fixture(
            replace(fixture, factors=fixture.factors.drop(columns=["momentum_5d"]))
        )
    for value in (np.nan, np.inf, -np.inf):
        factors = fixture.factors.copy()
        factors.iloc[5, 0] = value
        with pytest.raises(ValueError, match="nonfinite"):
            validate_fixture(replace(fixture, factors=factors))


def test_fixture_rejects_missing_calendar_asof_and_event_leakage() -> None:
    fixture = build_fixture()
    missing_index = fixture.close.index[10]
    with pytest.raises(ValueError, match="calendar"):
        validate_fixture(
            replace(
                fixture,
                close=fixture.close.drop(index=missing_index),
                volume=fixture.volume.drop(index=missing_index),
                factors=fixture.factors.drop(index=missing_index),
                weights=fixture.weights.drop(index=missing_index),
            )
        )
    with pytest.raises(ValueError, match="as-of"):
        validate_fixture(replace(fixture, asof="2026-12-05T21:00:00Z"))
    event = dict(fixture.events[0])
    event["available_at"] = "2026-12-05T21:00:00Z"
    with pytest.raises(ValueError, match="provenance"):
        validate_fixture(replace(fixture, events=(event,)))


def test_fixture_rejects_invalid_weight_sign_and_symbol_alignment() -> None:
    fixture = build_fixture()
    weights = fixture.weights.copy()
    weights.iloc[0, 0] = -0.01
    with pytest.raises(ValueError, match="weights"):
        validate_fixture(replace(fixture, weights=weights))
    weights = fixture.weights.copy()
    weights.columns = ["SYN_EQ_A", "OTHER", "SYN_GOLD_C"]
    with pytest.raises(ValueError, match="symbol ordering"):
        validate_fixture(replace(fixture, weights=weights))


def test_offline_wrapper_rejects_untrusted_pytest_overrides(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["PYTEST_ADDOPTS"] = "--ignore=tests"
    result = subprocess.run(
        ["bash", "scripts/ci/run_offline_e2e.sh", "--", sys.executable, "-c", "pass"],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "untrusted test/git environment override" in result.stderr


def test_exact_head_qualification_enforces_bounded_attempts() -> None:
    receipt = _valid_receipt()
    receipt["attempt"] = MAX_WORKFLOW_ATTEMPTS
    accepted = qualify_receipt(
        receipt, expected_sha=SHA, required_jobs=("core-e2e", "ruff")
    )
    assert accepted["qualified"] is True
    receipt["attempt"] = MAX_WORKFLOW_ATTEMPTS + 1
    rejected = qualify_receipt(
        receipt, expected_sha=SHA, required_jobs=("core-e2e", "ruff")
    )
    assert rejected["qualified"] is False
    assert any("maximum of 3" in failure for failure in rejected["failures"])


def test_archive_is_deterministic_and_stable_digest_excludes_execution_receipts(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "fixture.json").write_text('{"seed":20261206}\n', encoding="utf-8")
    (source / "execution.json").write_text('{"run_id":1}\n', encoding="utf-8")
    (source / "run-receipt.json").write_text('{"run_id":"one"}\n', encoding="utf-8")
    (source / "operations-run-bundle.json").write_text('{"run_id":"one"}\n', encoding="utf-8")
    (source / "workflow-evidence.json").write_text(
        '{"run_id":1,"attempt":1}\n', encoding="utf-8"
    )
    nested = source / "test-evidence"
    nested.mkdir()
    (nested / "pytest.txt").write_text("nested test receipt\n", encoding="utf-8")
    first = create_archive(source, tmp_path / "first.zip", metadata={"seed": 20261206})
    (source / "execution.json").write_text('{"run_id":2}\n', encoding="utf-8")
    (source / "run-receipt.json").write_text('{"run_id":"two"}\n', encoding="utf-8")
    (source / "operations-run-bundle.json").write_text('{"run_id":"two"}\n', encoding="utf-8")
    (source / "workflow-evidence.json").write_text(
        '{"run_id":2,"attempt":2}\n', encoding="utf-8"
    )
    second = create_archive(
        source, tmp_path / "second.zip", metadata={"seed": 20261206}
    )
    assert first["stable_sha256"] == second["stable_sha256"]
    assert first["archive_sha256"] != second["archive_sha256"]
    assert verify_archive(tmp_path / "first.zip")["verified"] is True
    assert verify_archive(tmp_path / "second.zip")["verified"] is True


def test_archive_detects_modified_member(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "output.json").write_text('{"ok":true}\n', encoding="utf-8")
    archive_path = tmp_path / "evidence.zip"
    create_archive(source, archive_path)
    tampered = tmp_path / "tampered.zip"
    with (
        zipfile.ZipFile(archive_path) as original,
        zipfile.ZipFile(tampered, "w") as changed,
    ):
        for item in original.infolist():
            payload = original.read(item.filename)
            if item.filename == "output.json":
                payload = b'{"ok":false}\n'
            changed.writestr(item, payload)
    with pytest.raises(ValueError, match="integrity"):
        verify_archive(tampered)


def test_archive_rejects_symlink_and_hardlink_sources(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    target = source / "target.txt"
    target.write_text("evidence", encoding="utf-8")
    symlink = source / "linked.txt"
    try:
        symlink.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable on this runner")
    with pytest.raises(ValueError, match="symlink"):
        create_archive(source, tmp_path / "symlink.zip")
    symlink.unlink()
    hardlink = source / "hardlink.txt"
    try:
        os.link(target, hardlink)
    except OSError:
        pytest.skip("hardlinks are unavailable on this runner")
    with pytest.raises(ValueError, match="unlinked regular file"):
        create_archive(source, tmp_path / "hardlink.zip")


def test_archive_rejects_path_traversal(tmp_path: Path) -> None:
    malicious = tmp_path / "malicious.zip"
    with zipfile.ZipFile(malicious, "w") as archive:
        info = zipfile.ZipInfo("../escape.txt")
        info.external_attr = (0o100644) << 16
        archive.writestr(info, b"escape")
    with pytest.raises(ValueError, match="unsafe archive member"):
        verify_archive(malicious)


def test_repository_identity_accepts_names_containing_s() -> None:
    receipt = _valid_receipt()
    receipt["repository"] = "owner/stocks"
    result = qualify_receipt(
        receipt,
        expected_sha=SHA,
        required_jobs=("core-e2e", "ruff"),
        required_steps={
            "core-e2e": ("Run required check",),
            "ruff": ("Run required check",),
        },
    )
    assert result["qualified"] is True
    assert result["failures"] == []


def test_exact_head_qualification_requires_all_jobs_and_steps() -> None:
    receipt = _valid_receipt()
    result = qualify_receipt(
        receipt,
        expected_sha=SHA,
        required_jobs=("core-e2e", "ruff"),
        required_steps={
            "core-e2e": ("Run required check",),
            "ruff": ("Run required check",),
        },
    )
    assert result["qualified"] is True
    assert result["failures"] == []


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda r: r.update(head_sha="c" * 40), "exact target SHA"),
        (lambda r: r.update(pagination={"complete": False}), "pagination"),
        (lambda r: r["jobs"].pop(), "required job missing"),
        (lambda r: r["jobs"][0].update(conclusion="cancelled"), "did not succeed"),
        (lambda r: r["jobs"][0].update(conclusion="mystery"), "unknown conclusion"),
        (lambda r: r["jobs"][0]["steps"].clear(), "required step missing"),
        (lambda r: r["jobs"][1].update(id=1), "duplicate IDs"),
    ],
)
def test_exact_head_qualification_fails_closed(mutation, message: str) -> None:
    receipt = _valid_receipt()
    mutation(receipt)
    result = qualify_receipt(
        receipt,
        expected_sha=SHA,
        required_jobs=("core-e2e", "ruff"),
        required_steps={"core-e2e": ("Run required check",)},
    )
    assert result["qualified"] is False
    assert any(message in failure for failure in result["failures"])


def test_github_receipt_detects_incomplete_pagination() -> None:
    run = {
        "id": 34,
        "run_attempt": 1,
        "workflow_id": 12,
        "head_sha": SHA,
        "head_branch": "main",
        "event": "push",
        "repository": {"full_name": "example/rfa"},
        "path": ".github/workflows/tests.yml",
    }
    pages = [{"total_count": 2, "jobs": [{"id": 1}]}]
    receipt = receipt_from_github(run, pages, workflow_sha="b" * 40)
    assert receipt["pagination"]["complete"] is False
    assert receipt["workflow_path"] == ".github/workflows/tests.yml"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("status", "mystery", "unknown status"),
        ("conclusion", "mystery", "unknown conclusion"),
    ],
)
def test_unknown_optional_job_state_blocks_qualification(field, value, message):
    receipt = _valid_receipt()
    receipt["required_jobs"] = ["core-e2e"]
    receipt["optional_jobs"] = ["ruff"]
    receipt["jobs"][1]["required"] = False
    receipt["jobs"][1][field] = value
    result = qualify_receipt(
        receipt,
        expected_sha=SHA,
        required_jobs=("core-e2e",),
        required_steps={"core-e2e": ("Run required check",)},
    )
    assert result["qualified"] is False
    assert any(message in failure for failure in result["failures"])


def test_unknown_optional_step_state_blocks_qualification():
    receipt = _valid_receipt()
    receipt["required_jobs"] = ["core-e2e"]
    receipt["optional_jobs"] = ["ruff"]
    receipt["jobs"][1]["required"] = False
    receipt["jobs"][1]["steps"][0]["status"] = "mystery"
    result = qualify_receipt(
        receipt,
        expected_sha=SHA,
        required_jobs=("core-e2e",),
        required_steps={"core-e2e": ("Run required check",)},
    )
    assert result["qualified"] is False
    assert any("step with unknown status" in failure for failure in result["failures"])


def test_archive_rejects_extra_member_and_truncated_payload(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "result.json").write_text('{"ok":true}', encoding="utf-8")
    archive = tmp_path / "evidence.zip"
    create_archive(source, archive)
    with zipfile.ZipFile(archive, "a") as zipped:
        info = zipfile.ZipInfo("unmanifested.txt")
        info.external_attr = (0o100644) << 16
        zipped.writestr(info, b"extra")
    with pytest.raises(ValueError, match="missing or unexpected"):
        verify_archive(archive)

    truncated = tmp_path / "truncated.zip"
    data = archive.read_bytes()
    truncated.write_bytes(data[:-12])
    with pytest.raises((zipfile.BadZipFile, EOFError)):
        verify_archive(truncated)


def test_archive_rejects_oversized_source_and_nonregular_member(tmp_path: Path) -> None:
    from rfa.e2e.archive import MAX_FILE_BYTES

    source = tmp_path / "oversized-source"
    source.mkdir()
    (source / "large.bin").write_bytes(b"x" * (MAX_FILE_BYTES + 1))
    with pytest.raises(ValueError, match="exceeds size limit"):
        create_archive(source, tmp_path / "oversized.zip")

    nonregular = tmp_path / "nonregular.zip"
    with zipfile.ZipFile(nonregular, "w") as zipped:
        info = zipfile.ZipInfo("pipe")
        info.external_attr = (0o010644) << 16
        zipped.writestr(info, b"not a regular file")
    with pytest.raises(ValueError, match="unsafe archive member"):
        verify_archive(nonregular)


def test_wrong_workflow_definition_path_blocks_qualification() -> None:
    receipt = _valid_receipt()
    receipt["workflow_path"] = ".github/workflows/other.yml"
    result = qualify_receipt(
        receipt, expected_sha=SHA, required_jobs=("core-e2e", "ruff")
    )
    assert result["qualified"] is False
    assert any("workflow definition path" in failure for failure in result["failures"])





def test_offline_e2e_environment_strips_secrets_and_uses_private_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-inherited")
    monkeypatch.setenv("GITHUB_TOKEN", "must-not-be-inherited")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "must-not-be-inherited")
    monkeypatch.setenv("HTTPS_PROXY", "https://user:password@example.invalid")
    monkeypatch.setenv("DATABASE_URL", "postgres://user:password@db.invalid")
    monkeypatch.setenv("BROKER_API_KEY", "must-not-be-inherited")
    monkeypatch.setenv("RFA_TESTED_SHA", "a" * 40)
    isolated_home = tmp_path / "private-home"
    env = _offline_env(tmp_path / "guard", tmp_path / "repo", isolated_home=isolated_home)
    assert "OPENAI_API_KEY" not in env
    assert "GITHUB_TOKEN" not in env
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert "HTTPS_PROXY" not in env
    assert "DATABASE_URL" not in env
    assert "BROKER_API_KEY" not in env
    assert env["HOME"] == str(isolated_home)
    assert env["RFA_TESTED_SHA"] == "a" * 40
    assert env["RFA_OFFLINE"] == "1"
    assert isolated_home.stat().st_mode & 0o077 == 0



def test_offline_e2e_writes_exact_head_versioned_run_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RFA_TESTED_SHA", "c" * 40)
    monkeypatch.setenv("RFA_TESTED_BRANCH", "feat/epic12-ops-observability-issue23")
    receipt = _write_run_receipt(
        tmp_path,
        run_id="workflow-123-a1",
        started_at="2026-12-01T14:00:00Z",
        status="SUCCEEDED",
        seed=20261206,
        asof="2026-12-04T21:00:00Z",
        fixture_sha256="d" * 64,
    )
    from_file = json.loads((tmp_path / "run-receipt.json").read_text(encoding="utf-8"))
    assert receipt.as_dict() == from_file
    assert receipt.source_sha == "c" * 40
    assert receipt.branch == "feat/epic12-ops-observability-issue23"
    assert receipt.execution_mode == "OFFLINE_SIMULATION"
    assert receipt.fixture_seed == 20261206
    assert receipt.fixture_sha256 == "d" * 64
    verify_run_receipt(receipt)



def test_operations_bundle_captures_failed_stage_and_redacted_incident(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RFA_TESTED_SHA", "c" * 64)
    monkeypatch.setenv("RFA_TESTED_BRANCH", "feat/epic12-ops-observability-issue23")
    workspace = tmp_path / "workspace"
    workspace.mkdir(mode=0o700)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    receipt = _write_run_receipt(
        evidence,
        run_id="workflow-124-a1",
        started_at="2026-12-01T14:00:00Z",
        status="FAILED",
        seed=20261206,
        asof="2026-12-04T21:00:00Z",
        fixture_sha256=None,
    )
    bundle = _write_operations_bundle(
        workspace,
        evidence,
        receipt,
        [{"id": "synthetic-fixture", "status": "failed", "rows": 0}],
        failure={"error_type": "ValueError", "error_code": "SYNTHETIC_FIXTURE_INVALID"},
    )
    assert [event["event_type"] for event in bundle["events"]] == [
        "e2e.stage",
        "incident",
        "metric.snapshot",
    ]
    assert bundle["events"][0]["severity"] == "ERROR"
    assert bundle["events"][1]["payload"]["error_type"] == "ValueError"
    assert "operations-run-bundle.json" in {
        path.name for path in evidence.iterdir()
    }


def test_diagnostic_archive_is_verified_when_qualification_fails(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "fixture.json").write_text(
        '{"seed":20261206}\\n', encoding="utf-8"
    )
    failure = {
        "stages": [{"id": "native-engine", "status": "failed"}],
        "error_type": "RuntimeError", "error_code": "REQUIRED_NATIVE_ENGINE_FAILED",
    }
    result = _archive_evidence(
        evidence,
        tmp_path / "artifacts",
        seed=20261206,
        asof="2026-12-04T21:00:00Z",
        stages=failure["stages"],
        fixture_sha256=None,
        qualification_passed=False,
        failure=failure,
    )
    assert result["verified"] is True
    assert result["qualification_passed"] is False
    verified = verify_archive(result["archive_path"])
    assert verified["verified"] is True
    assert "e2e-failure.json" in {
        record["path"] for record in verified["manifest"]["files"]
    }



def test_runner_rejects_unbounded_timeout(tmp_path: Path) -> None:
    from rfa.e2e.runner import run_e2e

    with pytest.raises(ValueError, match="between 1 and 900"):
        run_e2e(output_dir=tmp_path / "out", timeout=901)


def test_runner_subprocess_timeout_is_enforced(tmp_path: Path) -> None:
    from rfa.e2e.runner import _run

    with pytest.raises(subprocess.TimeoutExpired):
        _run(
            [sys.executable, "-c", "import time; time.sleep(2)"],
            cwd=tmp_path,
            env=os.environ.copy(),
            timeout=1,
        )


def test_success_archive_rejects_missing_required_evidence(tmp_path: Path) -> None:
    from rfa.e2e.runner import _archive_evidence

    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "fixture.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="required E2E evidence is missing"):
        _archive_evidence(
            evidence,
            tmp_path,
            seed=1,
            asof="2026-12-04T21:00:00Z",
            stages=[],
            fixture_sha256=None,
            qualification_passed=None,
        )


def test_malformed_runner_output_produces_verified_diagnostic_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rfa.e2e import runner as e2e_runner

    monkeypatch.setattr(e2e_runner, "install_offline_network_guard", lambda: None)
    monkeypatch.setattr(
        e2e_runner.shutil, "which", lambda command, path=None: f"/fake/{command}"
    )

    def fake_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if command[0] == "rfa-question":
            return subprocess.CompletedProcess(
                command, 0, '{"schema":"rfa/1"}', ""
            )
        if command[0] == "rfa-answer":
            return subprocess.CompletedProcess(command, 0, "not-json", "")
        raise AssertionError(f"unexpected command: {command}")

    monkeypatch.setattr(e2e_runner, "_run", fake_run)
    output_dir = tmp_path / "out"
    with pytest.raises(RuntimeError, match="JSONDecodeError"):
        e2e_runner.run_e2e(output_dir=output_dir, timeout=5)
    archive_path = output_dir / "rfa-e2e-evidence.zip"
    assert verify_archive(archive_path)["verified"] is True
    with zipfile.ZipFile(archive_path) as archive_file:
        assert "e2e-failure.json" in archive_file.namelist()
        failure = json.loads(archive_file.read("e2e-failure.json"))
    assert failure["error_type"] == "JSONDecodeError"
    assert "error" not in failure



def test_qualification_rejects_receipt_from_another_retry_attempt() -> None:
    receipt = _valid_receipt()
    result = qualify_receipt(
        receipt,
        expected_sha=SHA,
        required_jobs=("core-e2e", "ruff"),
        expected_run_id=34,
        expected_attempt=2,
    )
    assert result["qualified"] is False
    assert result["selected_attempt"] == 1
    assert any(
        "workflow attempt does not match expected attempt" in item
        for item in result["failures"]
    )


def test_qualification_rejects_receipt_from_another_workflow_run() -> None:
    result = qualify_receipt(
        _valid_receipt(),
        expected_sha=SHA,
        required_jobs=("core-e2e", "ruff"),
        expected_run_id=35,
        expected_attempt=1,
    )
    assert result["qualified"] is False
    assert any(
        "workflow run ID does not match expected run ID" in item
        for item in result["failures"]
    )


def test_retry_artifact_selection_is_scoped_to_run_and_attempt() -> None:
    workflow = Path(".github/workflows/tests.yml").read_text(encoding="utf-8")
    assert "rfa-qualification-${{ github.run_id }}-${{ github.run_attempt }}" in workflow
    assert 'pattern: "*-test-evidence-${{ github.run_id }}-${{ github.run_attempt }}"' in workflow



def test_archive_rejects_file_replaced_by_symlink_between_stat_and_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rfa.e2e.archive as archive_module

    source = tmp_path / "source"
    source.mkdir()
    target = source / "payload.txt"
    target.write_text("trusted evidence", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("attacker-controlled", encoding="utf-8")
    real_open = os.open
    swapped = False

    def swap_before_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal swapped
        if path == "payload.txt" and dir_fd is not None and not swapped:
            swapped = True
            target.unlink()
            target.symlink_to(outside)
        if dir_fd is None:
            return real_open(path, flags, mode)
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(archive_module.os, "open", swap_before_open)
    with pytest.raises(ValueError, match="linked or changed"):
        archive_module._safe_regular_files(source)
    assert swapped is True
    assert outside.read_text(encoding="utf-8") == "attacker-controlled"



def test_archive_rejects_symlinked_archive_input_and_output(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "payload.txt").write_text("evidence", encoding="utf-8")
    target = tmp_path / "target.zip"
    target.write_bytes(b"do not follow")
    output_link = tmp_path / "output-link.zip"
    output_link.symlink_to(target)
    with pytest.raises(ValueError, match="destination"):
        create_archive(source, output_link)
    assert target.read_bytes() == b"do not follow"

    valid_archive = tmp_path / "valid.zip"
    create_archive(source, valid_archive)
    input_link = tmp_path / "input-link.zip"
    input_link.symlink_to(valid_archive)
    with pytest.raises(ValueError, match="regular, unlinked"):
        verify_archive(input_link)


def test_streaming_subprocess_tees_and_preserves_partial_output_on_timeout(
    tmp_path: Path, capsys
) -> None:
    code = (
        "import sys, time; "
        "print('profile-stdout', flush=True); "
        "print('profile-stderr', file=sys.stderr, flush=True); "
        "time.sleep(5)"
    )
    with pytest.raises(subprocess.TimeoutExpired) as raised:
        _run_streaming(
            [sys.executable, "-c", code],
            cwd=tmp_path,
            env=os.environ.copy(),
            timeout=1,
        )
    assert "profile-stdout" in (raised.value.output or "")
    assert "profile-stderr" in (raised.value.stderr or "")
    captured = capsys.readouterr()
    assert "profile-stdout" in captured.out
    assert "profile-stderr" in captured.err


def test_qualification_contract_lists_every_workflow_job() -> None:
    import yaml

    from rfa.e2e.qualification import (
        EXPECTED_WORKFLOW_PATH,
        OPTIONAL_QUALIFICATION_JOBS,
        REQUIRED_QUALIFICATION_JOBS,
        REQUIRED_QUALIFICATION_STEPS,
    )

    repo_root = Path(__file__).resolve().parents[1]
    workflow_path = repo_root / EXPECTED_WORKFLOW_PATH
    workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    jobs = workflow["jobs"]

    workflow_job_names = {job["name"] for job in jobs.values()}
    contract_job_names = set(REQUIRED_QUALIFICATION_JOBS) | set(OPTIONAL_QUALIFICATION_JOBS)

    assert workflow_job_names == contract_job_names

    evidence_needs = set(jobs["qualification-evidence"]["needs"])
    expected_needs = set(jobs.keys()) - {"qualification-evidence"}
    assert evidence_needs == expected_needs

    for job_key, job in jobs.items():
        job_name = job["name"]
        if job_name in REQUIRED_QUALIFICATION_STEPS:
            step_names = [step["name"] for step in job.get("steps", []) if "name" in step]
            for required_step in REQUIRED_QUALIFICATION_STEPS[job_name]:
                assert required_step in step_names, (
                    f"Missing step {required_step!r} in job {job_key!r} ({job_name})"
                )


def test_qualification_command_line_matches_contract() -> None:
    from rfa.e2e.qualification import (
        EXPECTED_WORKFLOW_PATH,
        REQUIRED_QUALIFICATION_JOBS,
        REQUIRED_QUALIFICATION_STEPS,
    )

    repo_root = Path(__file__).resolve().parents[1]
    workflow_text = (repo_root / EXPECTED_WORKFLOW_PATH).read_text(encoding="utf-8")

    required_jobs = set(re.findall(r'--required-job "([^"]+)"', workflow_text))
    required_steps = set(re.findall(r'--required-step "([^"]+)"', workflow_text))

    expected_jobs = set(REQUIRED_QUALIFICATION_JOBS)
    expected_steps = {
        f"{job_name}={step_name}"
        for job_name, step_names in REQUIRED_QUALIFICATION_STEPS.items()
        for step_name in step_names
    }

    assert required_jobs == expected_jobs
    assert required_steps == expected_steps

