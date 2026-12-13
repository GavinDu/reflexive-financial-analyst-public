"""Local publication gate: real snapshot files, controlled Ruff process receipts."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import rfa_evidence_lint_gate as gate


@pytest.fixture
def snapshots(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "main.py").write_text("import os\n", encoding="utf-8")
    candidate = tmp_path / "candidate"
    shutil.copytree(source, candidate)
    folder = candidate / "verification/rfa-e2e/run"
    folder.mkdir(parents=True)
    (folder / "generator.py.txt").write_text("import os\n", encoding="utf-8")
    return source, candidate


def diagnostic(root, *, code="F401", filename="main.py"):
    return {"filename": str(root / filename), "code": code, "message": "example",
            "location": {"row": 1, "column": 1}}


def install_runner(monkeypatch, response):
    calls = []

    def run(args, **kwargs):
        calls.append(kwargs["cwd"])
        assert args == [sys.executable, "-I", "-m", "ruff", "check", ".", "--no-cache", "--output-format", "json"]
        assert kwargs["check"] is False and kwargs["timeout"] == 180
        status, rows = response(kwargs["cwd"])
        return subprocess.CompletedProcess(args, status, json.dumps(rows), "")

    monkeypatch.setattr(gate.subprocess, "run", run)
    return calls


def test_residual_lint_is_not_full_pass(snapshots, monkeypatch):
    calls = install_runner(monkeypatch, lambda root: (1, [diagnostic(root)]))
    result = gate.verify_publication(*snapshots)
    assert calls == list(snapshots)
    assert result["evidence_only_passed"] is True
    assert result["full_ruff_passed"] is False
    assert result["release_authorized"] is False
    assert result["ruff_findings"] == 1
    assert len(result["added_evidence"][0]["sha256"]) == 64


def test_clean_lint_still_not_release_authority(snapshots, monkeypatch):
    install_runner(monkeypatch, lambda root: (0, []))
    result = gate.verify_publication(*snapshots)
    assert result["full_ruff_passed"] is True
    assert result["release_authorized"] is False


@pytest.mark.parametrize("change", ["modified", "removed", "mode", "python", "config", "outside", "executable", "symlink", "hardlink"])
def test_reject_unsafe_tree_before_ruff(snapshots, monkeypatch, change):
    source, candidate = snapshots
    path = candidate / "main.py"
    evidence = candidate / "verification/rfa-e2e/run"
    if change == "modified":
        path.write_text("print(1)\n", encoding="utf-8")
    elif change == "removed":
        path.unlink()
    elif change == "mode":
        path.chmod(0o755)
    elif change == "python":
        (evidence / "generator.py").touch()
    elif change == "config":
        (evidence / "ruff.toml").touch()
    elif change == "outside":
        (candidate / "unexpected.txt").touch()
    elif change == "executable":
        (evidence / "generator.py.txt").chmod(0o755)
    elif change == "symlink":
        (evidence / "linked.txt").symlink_to(source / "main.py")
    else:
        os.link(source / "main.py", evidence / "linked.txt")
    calls = install_runner(monkeypatch, lambda root: (0, []))
    with pytest.raises(ValueError):
        gate.verify_publication(source, candidate)
    assert not calls


def test_same_count_different_finding_rejected(snapshots, monkeypatch):
    source, candidate = snapshots
    install_runner(monkeypatch, lambda root: (1, [diagnostic(root, code="F401" if root == source else "I001")]))
    with pytest.raises(ValueError, match="changes Ruff diagnostics"):
        gate.verify_publication(source, candidate)


@pytest.mark.parametrize("status,rows", [(2, []), (1, []), (0, [{}]), (1, [{}]), (1, {})])
def test_bad_ruff_receipt_rejected(snapshots, monkeypatch, status, rows):
    install_runner(monkeypatch, lambda root: (status, rows))
    with pytest.raises(ValueError):
        gate.verify_publication(*snapshots)


def test_outside_diagnostic_rejected(snapshots, monkeypatch):
    install_runner(monkeypatch, lambda root: (1, [diagnostic(root, filename="../outside.py")]))
    with pytest.raises(ValueError):
        gate.verify_publication(*snapshots)


def test_mutated_snapshot_rejected(snapshots, monkeypatch):
    def mutate(root):
        (root / "main.py").write_text("print(1)\n", encoding="utf-8")
        return 0, []

    install_runner(monkeypatch, mutate)
    with pytest.raises(ValueError, match="snapshot changed"):
        gate.verify_publication(*snapshots)


def test_identical_and_nested_snapshots_rejected(snapshots):
    source, _ = snapshots
    with pytest.raises(ValueError, match="independent snapshots"):
        gate.verify_publication(source, source)
    with pytest.raises(ValueError, match="independent snapshots"):
        gate.verify_publication(source, source / Path("nested"))


def test_no_new_evidence_refused(snapshots):
    source, candidate = snapshots
    shutil.rmtree(candidate / "verification")
    with pytest.raises(ValueError, match="new evidence"):
        gate.verify_publication(source, candidate)


def test_symlink_directory_refused(snapshots):
    source, candidate = snapshots
    (candidate / "verification/rfa-e2e/linked").symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match="linked paths"):
        gate.verify_publication(source, candidate)
