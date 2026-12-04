"""CPython 3.13.5 is the single supported RFA interpreter, not a matrix."""
from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_exact_cpython_3135_and_package_contract():
    # This is intentionally the exact patch version, not any Python 3.13.
    assert sys.implementation.name == "cpython"
    assert sys.version_info[:3] == (3, 13, 5)
    assert (ROOT / ".python-version").read_text().strip() == "3.13.5"
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert project["project"]["requires-python"] == "==3.13.5"


def test_all_ci_jobs_use_only_3135_and_prove_the_interpreter():
    workflow = (ROOT / ".github/workflows/tests.yml").read_text()
    assert re.findall(r'python-version: "([^"]+)"', workflow) == ["3.13.5"] * 3
    assert workflow.count("sys.version_info[:3] == (3, 13, 5)") == 3
    assert workflow.count("sys.implementation.name == 'cpython'") == 3
    assert "python-version: \"3.12\"" not in workflow
    # Stacked 3.13.5 feature PRs require CI before they can be independently
    # reviewed; unrestricted PR base targeting is read-only, never token write.
    assert re.search(r"(?m)^  pull_request:\s*$", workflow)
    assert workflow.count("branches: [main]") == 1  # push only
    assert "permissions:\n  contents: read" in workflow


def test_exact_native_engine_pins_stay_compatible_and_separate():
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())[
        "project"]["optional-dependencies"]
    assert extras["nautilus"] == ["nautilus_trader==2.0.0rc9"]
    assert extras["vectorbt"] == ["vectorbt==1.2.1"]
    assert extras["backtest_engines"] == [
        "nautilus_trader==2.0.0rc9", "vectorbt==1.2.1",
    ]


def test_runtime_guard_sources_use_only_exact_3135():
    # Inspect source without invoking the CLI effect auditor from inside
    # its own runtime guard; this is an additional manifest/CI invariant,
    # not a security claim about dynamic Python dispatch.
    static_source = (ROOT / "rfa" / "entrypoint_inventory.py").read_text()
    worker_source = (ROOT / "rfa" / "runtime_effect_audit.py").read_text()
    assert 'sys.version_info[:5] != (3, 13, 5, "final", 0)' in static_source
    assert 'sys.implementation.name != "cpython"' in static_source
    assert static_source.count("require_exact_runtime()") >= 2
    assert worker_source.count("require_exact_runtime()") >= 2
    assert "sys.version_info[:2] != (3, 12)" not in static_source + worker_source



@pytest.mark.parametrize("module_name,function_name,arguments", [
    ("rfa.entrypoint_inventory", "audit_published_routes", (ROOT,)),
    ("rfa.runtime_effect_audit", "audit_critical_runtime_routes",
     (ROOT, {"schema": "rfa/1"})),
])
def test_fake_cpython_3135_identity_denied_even_with_matching_version(
        monkeypatch, module_name, function_name, arguments):
    """Version checks must not accept spoofed alternate interpreter names."""
    import importlib

    module = importlib.import_module(module_name)
    spoof = SimpleNamespace(
        version_info=(3, 13, 5, "final", 0),
        implementation=SimpleNamespace(name="pypy"),
    )
    inventory = importlib.import_module("rfa.entrypoint_inventory")
    monkeypatch.setattr(inventory, "sys", spoof)
    monkeypatch.setattr(module, "sys", spoof)
    with pytest.raises(RuntimeError, match="CPython 3.13.5"):
        getattr(module, function_name)(*arguments)
