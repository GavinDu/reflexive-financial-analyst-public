"""Fault injection and real-process tests for inventory publication."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import rfa_expected_collection as expected
from scripts.rfa_pytest_inventory import InventoryRecorder

ROOT = Path(__file__).resolve().parents[1]
HEAD = "a" * 40


def child_env():
    env = dict(os.environ)
    env.pop("PYTEST_ADDOPTS", None)
    env.pop("PYTEST_PLUGINS", None)
    env.update(PYTHONPATH=str(ROOT), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    return env


def test_execution_publish_fails_closed_on_fsync_error(tmp_path, monkeypatch):
    output = tmp_path / "actual.json"
    recorder = InventoryRecorder(HEAD, "run-1", output)

    def fail(_fd):
        raise OSError("injected sync failure")

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(OSError, match="injected sync failure"):
        recorder.pytest_sessionfinish(SimpleNamespace(exitstatus=0), 0)
    assert not output.exists()
    assert list(tmp_path.iterdir()) == []


def test_collection_publish_fails_closed_on_fsync_error(tmp_path, monkeypatch):
    output = tmp_path / "expected.json"

    def fake_collect(args, plugins):
        recorder = plugins[0]
        recorder.finished = True
        recorder.nodeids = ["test_example.py::test_ok"]
        return 0

    def fail(_fd):
        raise OSError("injected sync failure")

    monkeypatch.setattr(expected.pytest, "main", fake_collect)
    monkeypatch.setattr(os, "fsync", fail)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    monkeypatch.delenv("PYTEST_PLUGINS", raising=False)
    assert expected.main(["--head", HEAD, "--output", str(output)]) == 1
    assert not output.exists()
    assert list(tmp_path.iterdir()) == []


def test_publisher_complete_private_single_link(tmp_path):
    from scripts.inventory_publication import publish_inventory

    output = tmp_path / "inventory.json"
    raw = b'{"nodeids": ["test_example.py::test_ok"]}'
    publish_inventory(output, raw)
    assert output.read_bytes() == raw
    assert output.stat().st_nlink == 1
    assert output.stat().st_mode & 0o777 == 0o600
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("kind", ["existing", "dangling-symlink", "symlink"])
def test_existing_destination_never_replaced(tmp_path, kind):
    from scripts.inventory_publication import publish_inventory

    output = tmp_path / "inventory.json"
    target = tmp_path / "other"
    if kind == "existing":
        output.write_bytes(b"original")
    else:
        if kind == "symlink":
            target.write_bytes(b"original")
        output.symlink_to(target)
    before = sorted(p.name for p in tmp_path.iterdir())
    with pytest.raises(FileExistsError):
        publish_inventory(output, b"new")
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    if kind == "existing":
        assert output.read_bytes() == b"original"
    else:
        assert output.is_symlink() and output.readlink() == target
        assert target.exists() == (kind == "symlink")
        if target.exists():
            assert target.read_bytes() == b"original"


def test_racing_writer_preserved(tmp_path, monkeypatch):
    from scripts.inventory_publication import publish_inventory

    output = tmp_path / "inventory.json"
    link = os.link

    def compete(src, dst, **kwargs):
        assert Path(src).read_bytes() == b"ours"
        assert not output.exists()
        output.write_bytes(b"winner")
        return link(src, dst, **kwargs)

    monkeypatch.setattr(os, "link", compete)
    with pytest.raises(FileExistsError):
        publish_inventory(output, b"ours")
    assert output.read_bytes() == b"winner"
    assert list(tmp_path.iterdir()) == [output]


def test_stream_open_failure_closes_descriptor(tmp_path, monkeypatch):
    from scripts.inventory_publication import publish_inventory

    opened = []

    def fail(fd, *args):
        opened.append(fd)
        raise OSError("stream open failure")

    monkeypatch.setattr(os, "fdopen", fail)
    with pytest.raises(OSError, match="stream open failure"):
        publish_inventory(tmp_path / "inventory.json", b"data")
    assert list(tmp_path.iterdir()) == []
    assert len(opened) == 1
    with pytest.raises(OSError):
        os.fstat(opened[0])


@pytest.mark.parametrize("raw", [b"", bytearray(b"x"), pytest.param(b"x" * (4 * 1024 * 1024 + 1), id="oversized")])
def test_bounded_payload(raw, tmp_path):
    from scripts.inventory_publication import publish_inventory

    with pytest.raises(ValueError, match="4 MiB"):
        publish_inventory(tmp_path / "inventory.json", raw)
    assert list(tmp_path.iterdir()) == []


def test_crash_before_publication_never_exposes_destination(tmp_path):
    output = tmp_path / "inventory.json"
    result = subprocess.run([sys.executable, "-c", '''
import os, sys
from pathlib import Path
from scripts.inventory_publication import publish_inventory
os.link = lambda *args, **kwargs: os._exit(42)
publish_inventory(Path(sys.argv[1]), b"complete bytes")
''', str(output)], cwd=tmp_path, env=child_env(), capture_output=True, check=False, timeout=10)
    assert result.returncode == 42
    assert not output.exists()
    staged = list(tmp_path.glob(".rfa-inventory-*"))
    assert len(staged) == 1
    assert staged[0].read_bytes() == b"complete bytes"
    assert staged[0].stat().st_mode & 0o777 == 0o600


def test_directory_sync_failure_reports_error_not_partial_bytes(tmp_path, monkeypatch):
    from scripts.inventory_publication import publish_inventory

    output = tmp_path / "inventory.json"
    fsync = os.fsync
    calls = []

    def fail_second(fd):
        calls.append(fd)
        if len(calls) == 2:
            raise OSError("directory sync failed")
        return fsync(fd)

    monkeypatch.setattr(os, "fsync", fail_second)
    with pytest.raises(OSError, match="directory sync failed"):
        publish_inventory(output, b"complete")
    assert output.read_bytes() == b"complete"
    assert output.stat().st_nlink == 1
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("direct_script", [False, True])
def test_real_separate_collection_and_execution(tmp_path, direct_script):
    from scripts.pytest_phase_evidence import phase_issues

    source = tmp_path / "source"
    source.mkdir()
    (source / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (source / "test_sample.py").write_text('''import pytest
@pytest.mark.parametrize("payload", [pytest.param("x" * (4 * 1024 * 1024 + 1), id="oversized"), "small"])
def test_ok(payload): assert payload
''', encoding="utf-8")
    expected_path, actual_path = tmp_path / "expected.json", tmp_path / "actual.json"
    entry = [str(ROOT / "scripts/rfa_expected_collection.py")] if direct_script else ["-m", "scripts.rfa_expected_collection"]
    env = child_env()
    collected = subprocess.run([sys.executable, *entry, "--head", HEAD, "--output", str(expected_path)], cwd=source, env=env, capture_output=True, text=True, check=False, timeout=20)
    assert collected.returncode == 0, collected.stdout + collected.stderr
    env.update(RFA_INVENTORY_HEAD=HEAD, RFA_INVENTORY_RUN_ID="run-1", RFA_INVENTORY_OUTPUT=str(actual_path))
    executed = subprocess.run([sys.executable, "-m", "pytest", "-p", "scripts.rfa_pytest_inventory", "-W", "error"], cwd=source, env=env, capture_output=True, text=True, check=False, timeout=20)
    assert executed.returncode == 0, executed.stdout + executed.stderr
    expected_data = json.loads(expected_path.read_bytes())
    actual_data = json.loads(actual_path.read_bytes())
    assert len(expected_data["nodeids"]) == 2
    assert expected_path.stat().st_size < 1024 and actual_path.stat().st_size < 4096
    assert set(expected_data["nodeids"]) == set(actual_data["collected"]) == {r["nodeid"] for r in actual_data["executed"]}
    assert phase_issues(actual_data, actual_data["executed"]) == []
    assert expected_path.stat().st_nlink == actual_path.stat().st_nlink == 1
    assert not list(tmp_path.glob(".rfa-inventory-*"))
