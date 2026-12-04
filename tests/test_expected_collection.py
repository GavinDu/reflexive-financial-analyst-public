"""Real child-process collection and execution tests; no native E2E claims."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.rfa_expected_collection import CollectionRecorder

ROOT = Path(__file__).resolve().parents[1]
HEAD = "a" * 40


def environment():
    env = dict(os.environ)
    env.pop("PYTEST_ADDOPTS", None)
    env.pop("PYTEST_PLUGINS", None)
    env.update(PYTHONPATH=str(ROOT), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    return env


def collect(tmp_path, env=None, head=HEAD):
    # A child process under a workspace temp directory must not inherit
    # the parent project's pytest root/configuration or its node-ID prefix.
    config = tmp_path / "pytest.ini"
    if not config.exists():
        config.write_text("[pytest]\n", encoding="utf-8")
    output = tmp_path / "expected.json"
    result = subprocess.run(
        [sys.executable, "-m", "scripts.rfa_expected_collection", "--head", head,
         "--output", str(output)], cwd=tmp_path, env=environment() if env is None else env,
        capture_output=True, text=True, check=False, timeout=30,
    )
    return result, output


def test_real_collection_matches_separate_execution(tmp_path):
    (tmp_path / "test_sample.py").write_text(
        'import pytest\n@pytest.mark.parametrize("x", [2, 1])\ndef test_ok(x): assert x > 0\n',
        encoding="utf-8",
    )
    result, output = collect(tmp_path)
    assert result.returncode == 0, result.stderr + result.stdout
    expected = json.loads(output.read_bytes())
    assert expected == {"head_sha": HEAD, "nodeids": ["test_sample.py::test_ok[1]", "test_sample.py::test_ok[2]"]}
    env = environment()
    actual = tmp_path / "actual.json"
    env.update(RFA_INVENTORY_HEAD=HEAD, RFA_INVENTORY_RUN_ID="run-1", RFA_INVENTORY_OUTPUT=str(actual))
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "scripts.rfa_pytest_inventory", "-W", "error"],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=False, timeout=30,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert set(json.loads(actual.read_bytes())["collected"]) == set(expected["nodeids"])


def test_collection_does_not_run_body(tmp_path):
    (tmp_path / "test_sample.py").write_text(
        'def test_bad():\n    from pathlib import Path\n    Path("body-ran").touch()\n    assert False\n', encoding="utf-8",
    )
    result, output = collect(tmp_path)
    assert result.returncode == 0
    assert output.exists()
    assert not (tmp_path / "body-ran").exists()


@pytest.mark.parametrize("source", ["def test_bad(:\n", "x = 1\n", "import pytest\npytest.skip('module', allow_module_level=True)\n", "import warnings\nwarnings.warn('bad')\ndef test_ok(): pass\n"])
def test_bad_collection_never_writes_manifest(tmp_path, source):
    (tmp_path / "test_sample.py").write_text(source, encoding="utf-8")
    result, output = collect(tmp_path)
    assert result.returncode != 0
    assert not output.exists()


@pytest.mark.parametrize("key,value", [("PYTEST_ADDOPTS", "-k ok"), ("PYTEST_PLUGINS", "unknown"), ("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "0")])
def test_ambient_options_rejected(tmp_path, key, value):
    (tmp_path / "test_sample.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    env = environment()
    env[key] = value
    result, output = collect(tmp_path, env)
    assert result.returncode != 0
    assert not output.exists()


def test_existing_output_unchanged(tmp_path):
    (tmp_path / "expected.json").write_text("sentinel", encoding="utf-8")
    result, output = collect(tmp_path)
    assert result.returncode != 0
    assert output.read_text() == "sentinel"


def test_invalid_head(tmp_path):
    result, output = collect(tmp_path, head="latest")
    assert result.returncode != 0
    assert not output.exists()


@pytest.mark.parametrize("field,value", [("finished", False), ("failures", 1), ("deselected", 1), ("warnings", 1), ("executed", True), ("nodeids", []), ("nodeids", ["same", "same"]), ("nodeids", ["bad\x00id"])])
def test_unclean_recorder(field, value):
    recorder = CollectionRecorder()
    recorder.finished = True
    recorder.nodeids = ["test_sample.py::test_ok"]
    setattr(recorder, field, value)
    with pytest.raises(ValueError, match="unclean"):
        recorder.manifest(HEAD, 0)


def test_deselection_hook_blocks_real_collection(tmp_path):
    (tmp_path / "test_sample.py").write_text("def test_ok(): pass\ndef test_drop(): pass\n", encoding="utf-8")
    (tmp_path / "conftest.py").write_text(
        'def pytest_collection_modifyitems(config, items):\n    removed = items.pop()\n    config.hook.pytest_deselected(items=[removed])\n', encoding="utf-8",
    )
    result, output = collect(tmp_path)
    assert result.returncode != 0
    assert not output.exists()


def test_config_addopts_selection_does_not_narrow_expected_manifest(tmp_path):
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = -k keep\n", encoding="utf-8")
    (tmp_path / "test_sample.py").write_text("def test_keep(): pass\ndef test_drop(): pass\n", encoding="utf-8")
    result, output = collect(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(output.read_bytes())["nodeids"] == [
        "test_sample.py::test_drop", "test_sample.py::test_keep",
    ]


def test_separate_expected_collection_blocks_real_reduced_execution(tmp_path):
    import hashlib

    from scripts.rfa_replit_receipt_gate import _inventory_issues

    (tmp_path / "test_sample.py").write_text("def test_keep(): pass\ndef test_drop(): pass\n", encoding="utf-8")
    result, expected = collect(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    env = environment()
    actual = tmp_path / "actual.json"
    env.update(RFA_INVENTORY_HEAD=HEAD, RFA_INVENTORY_RUN_ID="run-1", RFA_INVENTORY_OUTPUT=str(actual))
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "scripts.rfa_pytest_inventory", "-W", "error", "-k", "keep"],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=False, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    raw = actual.read_text(encoding="utf-8")
    tests = {"run_id": "run-1", "pytest": {
        "inventory_sha256": hashlib.sha256(raw.encode()).hexdigest(),
        "collected": 1, "executed": 1, "passed": 1, "errors": 0, "xpassed": 0,
    }}
    issues = _inventory_issues(tests, HEAD, raw, expected.read_text(encoding="utf-8"))
    assert "PYTEST_INVENTORY_COVERAGE_MISMATCH" in issues
    assert "PYTEST_INVENTORY_SESSION_NOT_CLEAN" in issues


def test_nested_workspace_collection_uses_child_root(tmp_path):
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    child = tmp_path / "workspace" / "nested" / "child"
    child.mkdir(parents=True)
    (child / "test_sample.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    result, output = collect(child)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(output.read_bytes())["nodeids"] == ["test_sample.py::test_ok"]
