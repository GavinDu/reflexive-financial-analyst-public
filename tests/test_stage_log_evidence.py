"""Synthetic local log-integrity regressions; not native execution evidence."""
import hashlib
import os

import pytest

from scripts.stage_log_evidence import MAX_LOG_BYTES, STAGES, log_issues, read_stage_logs


def fixtures():
    logs = {name: f"synthetic {name}\n".encode() for name in STAGES}
    stages = {name: {"log_sha256": hashlib.sha256(raw).hexdigest()} for name, raw in logs.items()}
    return stages, logs


def test_exact_binary_bytes():
    stages, logs = fixtures()
    assert log_issues(stages, logs) == []
    logs["pytest"] += b"\r\n"
    assert log_issues(stages, logs) == ["STAGE_PYTEST_LOG_HASH_MISMATCH"]


@pytest.mark.parametrize("name", STAGES)
def test_missing_log(name):
    stages, logs = fixtures()
    del logs[name]
    assert log_issues(stages, logs) == [f"STAGE_{name.upper()}_LOG_MISSING_OR_INVALID"]


@pytest.mark.parametrize("bad", [b"", "text", bytearray(b"test"), None])
def test_invalid_bytes(bad):
    stages, logs = fixtures()
    logs["ruff"] = bad
    assert log_issues(stages, logs) == ["STAGE_RUFF_LOG_MISSING_OR_INVALID"]


def test_no_log_bundle():
    stages, _ = fixtures()
    assert len(log_issues(stages, None)) == len(STAGES)


def test_forged_digest():
    stages, logs = fixtures()
    stages["pytest"]["log_sha256"] = "a" * 64
    assert log_issues(stages, logs) == ["STAGE_PYTEST_LOG_HASH_MISMATCH"]


def test_swapped_logs():
    stages, logs = fixtures()
    logs["pytest"], logs["ruff"] = logs["ruff"], logs["pytest"]
    assert set(log_issues(stages, logs)) == {
        "STAGE_PYTEST_LOG_HASH_MISMATCH", "STAGE_RUFF_LOG_HASH_MISMATCH",
    }


def write_logs(tmp_path):
    stages, logs = fixtures()
    for name, raw in logs.items():
        (tmp_path / f"{name}.log").write_bytes(raw)
    return stages, logs


def test_disk_roundtrip(tmp_path):
    stages, logs = write_logs(tmp_path)
    actual = read_stage_logs(tmp_path)
    assert actual == logs
    assert log_issues(stages, actual) == []


@pytest.mark.parametrize("kind", ["missing", "symlink", "fifo", "directory", "hardlink", "oversized", "empty"])
def test_bad_disk_artifact(tmp_path, kind):
    write_logs(tmp_path)
    target = tmp_path / "pytest.log"
    target.unlink()
    if kind == "symlink":
        target.symlink_to(tmp_path / "ruff.log")
    elif kind == "fifo":
        os.mkfifo(target)
    elif kind == "directory":
        target.mkdir()
    elif kind == "hardlink":
        os.link(tmp_path / "ruff.log", target)
    elif kind == "oversized":
        with target.open("wb") as stream:
            stream.truncate(MAX_LOG_BYTES + 1)
    elif kind == "empty":
        target.touch()
    with pytest.raises((OSError, ValueError)):
        read_stage_logs(tmp_path)


def test_directory_symlink(tmp_path):
    real = tmp_path / "actual"
    real.mkdir()
    write_logs(real)
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)
    with pytest.raises(OSError):
        read_stage_logs(alias)


def test_descriptor_closed_when_stream_creation_fails(tmp_path, monkeypatch):
    write_logs(tmp_path)
    opened = []

    def fail(fd, *args, **kwargs):
        opened.append(fd)
        raise OSError("synthetic stream creation failure")

    monkeypatch.setattr(os, "fdopen", fail)
    with pytest.raises(OSError, match="synthetic stream creation failure"):
        read_stage_logs(tmp_path)
    assert len(opened) == 1
    with pytest.raises(OSError):
        os.fstat(opened[0])
