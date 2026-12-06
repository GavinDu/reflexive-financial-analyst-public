"""#131: shared source YAML is a pinned, bounded regular FD, never a pipe/link."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rfa import source_files
from rfa.source_yaml import MAX_SOURCE_YAML_BYTES, load_source_yaml

ROOT = Path(__file__).resolve().parents[1]
DOCUMENT = json.dumps({"schema": "rfa/1", "asof": "2026-11-14T15:00:00Z"})


def _cli(name: str, option: str, path: Path):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / name), option, str(path)],
        input=DOCUMENT,
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=12,
    
        check=False,)


@pytest.mark.parametrize(
    "name,option,source,context",
    [
        (
            "rfa-regime",
            "--file",
            "trend: 0.7\nvolatility: 0.2\ncredit_stress: 0.1\n",
            "RFA sidecar",
        ),
        (
            "rfa-scenarios",
            "--returns",
            "assets: [SPY, CASH]\nreturns: [[0.01, 0.0]]\n",
            "RFA sidecar",
        ),
        ("rfa-book", "--portfolio", "securities: []\n", "book"),
    ],
)
def test_regular_unlinked_sources_reach_model_only_cli(
    tmp_path, name, option, source, context
):
    path = tmp_path / "source.yaml"
    path.write_text(source, encoding="utf-8")
    assert load_source_yaml(path, context=context) is not None
    result = _cli(name, option, path)
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)
    assert output.get("broker_execution_allowed") is not True
    assert output.get("promotion_authorized") is not True


@pytest.mark.parametrize(
    "name,option,context",
    [
        ("rfa-regime", "--file", "RFA sidecar"),
        ("rfa-scenarios", "--returns", "RFA sidecar"),
        ("rfa-book", "--portfolio", "book"),
    ],
)
@pytest.mark.parametrize("kind", ["symlink", "hardlink"])
def test_linked_source_paths_denied_before_cli_model(
    tmp_path, name, option, context, kind
):
    real = tmp_path / "real.yaml"
    real.write_text("securities: []\ntrend: 0.7\n", encoding="utf-8")
    path = tmp_path / "source.yaml"
    if kind == "symlink":
        path.symlink_to(real)
    else:
        os.link(real, path)
    with pytest.raises(ValueError, match="linked|unsafe"):
        load_source_yaml(path, context=context)
    result = _cli(name, option, path)
    assert result.returncode != 0
    assert result.stdout == ""


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO required")
@pytest.mark.parametrize(
    "name,option,context",
    [
        ("rfa-regime", "--file", "RFA sidecar"),
        ("rfa-scenarios", "--returns", "RFA sidecar"),
        ("rfa-book", "--portfolio", "book"),
    ],
)
def test_fifo_source_fails_without_waiting_for_writer(tmp_path, name, option, context):
    path = tmp_path / "stream.yaml"
    os.mkfifo(path)
    with pytest.raises(ValueError, match="non-regular"):
        load_source_yaml(path, context=context)
    result = _cli(name, option, path)
    assert result.returncode != 0
    assert result.stdout == ""


def test_sparse_oversize_rejected_before_read(tmp_path, monkeypatch):
    path = tmp_path / "oversized.yaml"
    with path.open("wb") as fh:
        fh.truncate(MAX_SOURCE_YAML_BYTES + 1)
    original_read = source_files.os.read

    def impossible_read(fd, n):
        raise AssertionError("oversized file must not be read")

    with monkeypatch.context() as patch:
        patch.setattr(source_files.os, "read", impossible_read)
        with pytest.raises(ValueError, match="bounded byte limit"):
            load_source_yaml(path, context="RFA sidecar")
    result = _cli("rfa-regime", "--file", path)
    assert result.returncode != 0
    assert result.stdout == ""
    assert original_read is not None


def test_modified_open_inode_denied_even_if_new_yaml_would_parse(tmp_path, monkeypatch):
    path = tmp_path / "regime.yaml"
    path.write_text("trend: 0.7\nvolatility: 0.2\ncredit_stress: 0.1\n")
    original = source_files.os.fstat
    calls = 0

    def mutate_after_first_stat(fd):
        nonlocal calls
        result = original(fd)
        calls += 1
        if calls == 1:
            path.write_text("trend: 0.7\nvolatility: 0.2\ncredit_stress: 0.1\nnew: 1\n")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(source_files.os, "fstat", mutate_after_first_stat)
        with pytest.raises(ValueError, match="changed during read"):
            load_source_yaml(path, context="RFA sidecar")
    assert calls >= 2


def test_path_rebound_to_symlink_after_fd_open_is_denied(tmp_path, monkeypatch):
    path = tmp_path / "source.yaml"
    path.write_text("trend: 0.7\n")
    outsider = tmp_path / "outsider.yaml"
    outsider.write_text("trend: -0.7\n")
    original = source_files.os.fstat
    calls = 0

    def change_name_after_first_stat(fd):
        nonlocal calls
        result = original(fd)
        calls += 1
        if calls == 1:
            path.unlink()
            path.symlink_to(outsider)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(source_files.os, "fstat", change_name_after_first_stat)
        with pytest.raises(ValueError, match="changed during read"):
            load_source_yaml(path, context="RFA sidecar")


def test_invalid_utf8_and_duplicate_yaml_contract_preserved(tmp_path):
    path = tmp_path / "source.yaml"
    path.write_bytes(b"trend: \\xff\n")
    # Actual invalid UTF-8 octet, not a Python escape in a valid source.
    path.write_bytes(bytes.fromhex("7472656e643a20ff0a"))
    with pytest.raises(ValueError, match="valid UTF-8"):
        load_source_yaml(path, context="RFA sidecar")
    path.write_text("trend: 1\ntrend: 2\n")
    with pytest.raises(ValueError, match="duplicate RFA sidecar YAML key"):
        load_source_yaml(path, context="RFA sidecar")
