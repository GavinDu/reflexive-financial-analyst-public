"""#119 static inventory only; runtime SDK-effect containment is still #13."""
from __future__ import annotations

import tomllib
from copy import deepcopy
from pathlib import Path

import pytest

from rfa.entrypoint_inventory import (
    JOB,
    LOCAL,
    NETWORK,
    REVIEWED_ROUTES,
    _source_receipt,
    audit_published_routes,
)

ROOT = Path(__file__).resolve().parents[1]


def test_all_python3135_published_cli_routes_have_a_reviewed_source_receipt():
    result = audit_published_routes(ROOT)
    assert result == audit_published_routes(ROOT)
    assert result["runtime"] == "cpython-3.13.5-only"
    assert result["schema"] == "rfa/static-cli-effect-inventory/1"
    assert len(result["entries"]) == 21
    assert len(result["report_sha256"]) == 64
    configured = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert set(result["entries"]) == set(configured["project"]["scripts"])
    for name, data in result["entries"].items():
        assert data["target"] == configured["project"]["scripts"][name]
        assert data["declared_effect_tier"] in (LOCAL, NETWORK, JOB)
        assert data["broker_order_write_authorized"] is False
        assert len(data["source_sha256"]) == 64
    assert result["entries"]["rfa-explore"]["declared_effect_tier"] == NETWORK
    assert result["entries"]["rfa-drive-news"]["declared_effect_tier"] == NETWORK
    assert result["entries"]["rfa-anomaly-scan"]["declared_effect_tier"] == JOB
    assert result["dynamic_imports_network_and_sdk_effects_attested"] is False
    assert result["declared_effect_tiers_not_runtime_proof"] is True
    assert result["external_approval_attested"] is False
    assert result["broker_execution_allowed"] is False


@pytest.mark.parametrize("extra", [
    'rfa-place-order = "rfa.cli.rfa_tools:orders_main"\n',
    'rfa-extra = "rfa.cli.rfa_tools:book_main"\n',
])
def test_newly_published_cli_requires_reviewed_registry_update(tmp_path, extra):
    original = (ROOT / "pyproject.toml").read_text()
    original = original.replace(
        "[tool.setuptools.packages.find]",
        extra + "\n[tool.setuptools.packages.find]",
    )
    (tmp_path / "pyproject.toml").write_text(original)
    with pytest.raises(ValueError, match="unreviewed"):
        audit_published_routes(tmp_path)


def test_retargeted_or_deleted_existing_route_is_detected(tmp_path):
    original = (ROOT / "pyproject.toml").read_text()
    changed = original.replace(
        'rfa-gate = "rfa.cli.rfa_tools:gate_main"',
        'rfa-gate = "rfa.cli.rfa_tools:orders_main"')
    (tmp_path / "pyproject.toml").write_text(changed)
    with pytest.raises(ValueError, match="unreviewed"):
        audit_published_routes(tmp_path)
    dropped = original.replace(
        'rfa-gate = "rfa.cli.rfa_tools:gate_main"\n', "")
    (tmp_path / "pyproject.toml").write_text(dropped)
    with pytest.raises(ValueError, match="unreviewed"):
        audit_published_routes(tmp_path)


@pytest.mark.parametrize("invalid_spec", [
    ">=3.12,<3.13",
    ">=3.13,<3.14",
    "==3.13.4",
    "==3.13.6",
])
def test_cli_audit_refuses_every_nonexact_python_runtime(tmp_path, invalid_spec):
    original = (ROOT / "pyproject.toml").read_text()
    modified = original.replace('requires-python = "==3.13.5"',
                                f'requires-python = "{invalid_spec}"')
    assert modified != original
    (tmp_path / "pyproject.toml").write_text(modified)
    with pytest.raises(ValueError, match="Python 3.13.5 only"):
        audit_published_routes(tmp_path)


def test_static_source_ast_must_contain_the_exact_callable():
    with pytest.raises(ValueError, match="callable missing"):
        _source_receipt(ROOT, "rfa.cli.rfa_tools:place_live_order")
    with pytest.raises(ValueError, match="invalid reviewed"):
        _source_receipt(ROOT, "__import__('os'):system")
    with pytest.raises(ValueError, match="missing or symlinked"):
        _source_receipt(ROOT, "does.not.exist:main")


def test_source_hash_records_exact_bytes_without_executing_code(tmp_path):
    package = tmp_path / "probe"
    package.mkdir()
    (package / "demo.py").write_text(
        "def main():\n    raise RuntimeError('should not execute')\n")
    before = _source_receipt(tmp_path, "probe.demo:main")
    assert before["source"] == "probe/demo.py"
    (package / "demo.py").write_text(
        "def main():\n    raise RuntimeError('still not executed')\n")
    after = _source_receipt(tmp_path, "probe.demo:main")
    assert before["source_sha256"] != after["source_sha256"]


def test_registry_inventory_declares_not_observed_authority():
    original = deepcopy(REVIEWED_ROUTES)
    report = audit_published_routes(ROOT)
    assert REVIEWED_ROUTES == original
    assert all(not entry["broker_order_write_authorized"]
               for entry in report["entries"].values())
    assert report["broker_execution_allowed"] is False
