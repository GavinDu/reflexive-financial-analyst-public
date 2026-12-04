"""Collector helper tests: no Replit, package installation or native execution."""
import os
import subprocess
import sys

import pytest

from scripts.rfa_replit_v2_collect import (
    APP,
    child_env,
    parse_summary,
    require_admission,
    run_stage,
    source_state,
    verify_tracked_bytes,
)


@pytest.mark.parametrize("raw", [
    b"...\n12 passed in 0.04s\n",
    b"...\n12 passed in 61.20s (0:01:01)\n",
    b"===== 12 passed in 0.04s =====\n",
])
def test_clean_summary(raw):
    assert parse_summary(raw)["passed"] == 12


@pytest.mark.parametrize("raw", [
    b"", b"12 passed in 0.04s\nextra\n", b"12 passed, 1 skipped in 0.04s\n",
    b"12 passed, 1 warning in 0.04s\n", b"12 passed, 1 rerun in 0.04s\n",
    b"12 passed, 2 passed in 0.04s\n", b"0 passed in 0.04s\n",
    b"1 passed in 0.04s\n12 passed in 0.04s\n", b"12 passed, 1 error in 0.04s\n",
])
def test_incomplete_or_adverse_summary(raw):
    with pytest.raises(ValueError):
        parse_summary(raw)


def test_admission_is_bound_to_source_and_literal_free_flag():
    record = {"app_id": APP, "agent_model": "free agent model",
              "free_mode_verified": True, "head": "a" * 40, "tree": "b" * 40}
    require_admission(record, "a" * 40, "b" * 40)
    with pytest.raises(ValueError):
        require_admission(record, "a" * 40, "c" * 40)
    with pytest.raises(ValueError):
        require_admission(record | {"free_mode_verified": 1}, "a" * 40, "b" * 40)


def test_source_preflight_rejects_dirty_and_assume_unchanged(tmp_path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args],
                                       env=child_env()).decode().strip()
    git("init", "-q")
    git("remote", "add", "origin", "https://github.com/Synthetic-RFA/reflexive-financial-analyst.git")
    tracked = tmp_path / "file.txt"
    tracked.write_text("original", encoding="utf-8")
    git("add", "file.txt")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "test")
    head, tree = git("rev-parse", "HEAD"), git("rev-parse", "HEAD^{tree}")
    assert source_state(tmp_path, head, tree, pristine=True)["clean"]
    with pytest.raises(ValueError):
        source_state(tmp_path, "a" * 40, tree)
    tracked.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError):
        source_state(tmp_path, head, tree)
    git("update-index", "--assume-unchanged", "file.txt")
    with pytest.raises(ValueError):
        source_state(tmp_path, head, tree)


def test_child_environment_drops_test_selection_overrides(monkeypatch):
    for key in ("PYTEST_ADDOPTS", "PYTHONPATH", "GIT_DIR", "PIP_TARGET"):
        monkeypatch.setenv(key, "wrong")
        assert key not in child_env()


def test_stage_retains_nonzero_log_and_blocks(tmp_path):
    assert sys.version_info[:3] == (3, 13, 5)
    stage = run_stage(tmp_path, tmp_path, "pytest", ("python", "-c", "print('failed'); raise SystemExit(7)"), 5, 1024)
    assert stage["exit_code"] == 7 and stage["status"] == "BLOCKED"
    assert (tmp_path / "pytest.log").read_bytes() == b"failed\n"


def test_silent_successful_import_is_blocked_without_log(tmp_path):
    stage = run_stage(tmp_path, tmp_path, "cold_import", ("python", "-c", "pass"), 5, 1024)
    assert stage["status"] == "BLOCKED" and stage["exit_code"] == 0
    assert (tmp_path / "cold_import.log").read_bytes() == b""


@pytest.fixture
def tracked_repo(tmp_path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args],
                                       env=child_env()).decode().strip()
    git("init", "-q")
    git("remote", "add", "origin", "https://github.com/Synthetic-RFA/reflexive-financial-analyst.git")
    path = tmp_path / "script.py"
    path.write_bytes(b"original\n")
    git("add", "script.py")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "test")
    return tmp_path, path, git("rev-parse", "HEAD^{tree}"), git


def test_raw_tree_bytes_detect_same_size_replacement(tracked_repo):
    root, path, tree, _ = tracked_repo
    assert verify_tracked_bytes(root, tree) == 1
    before = path.stat()
    path.write_bytes(b"modified\n")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(ValueError, match="bytes mismatch"):
        verify_tracked_bytes(root, tree)


def test_raw_tree_modes_ignore_git_filemode_configuration(tracked_repo):
    root, path, tree, git = tracked_repo
    git("config", "core.filemode", "false")
    path.chmod(0o755)
    assert not git("status", "--porcelain")
    with pytest.raises(ValueError, match="mode mismatch"):
        verify_tracked_bytes(root, tree)


def test_raw_tree_does_not_follow_symlink(tracked_repo):
    root, path, tree, _ = tracked_repo
    other = root / "other"
    other.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(other)
    with pytest.raises(ValueError, match="unsupported tracked"):
        verify_tracked_bytes(root, tree)
