"""Unit tests for deterministic E2E fixtures, archives and qualification receipts."""

from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from reflexive.research.backtest import backtest
from rfa.e2e.archive import create_archive, verify_archive
from rfa.e2e.fixtures import build_fixture, canonical_fixture_sha256, validate_fixture
from rfa.e2e.qualification import qualify_receipt, receipt_from_github
from rfa.e2e.runner import _archive_evidence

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


def test_archive_is_deterministic_and_stable_digest_excludes_execution_receipts(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "fixture.json").write_text('{"seed":20261206}\n', encoding="utf-8")
    (source / "execution.json").write_text('{"run_id":1}\n', encoding="utf-8")
    (source / "workflow-evidence.json").write_text(
        '{"run_id":1,"attempt":1}\n', encoding="utf-8"
    )
    first = create_archive(source, tmp_path / "first.zip", metadata={"seed": 20261206})
    (source / "execution.json").write_text('{"run_id":2}\n', encoding="utf-8")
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



def test_diagnostic_archive_is_verified_when_qualification_fails(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "fixture.json").write_text(
        '{"seed":20261206}\\n', encoding="utf-8"
    )
    failure = {
        "stages": [{"id": "native-engine", "status": "failed"}],
        "error": "RuntimeError: required native engine failed",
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
