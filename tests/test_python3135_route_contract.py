"""Exact runtime admission at static, parent and worker boundaries."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from rfa import entrypoint_inventory as inventory
from rfa import runtime_effect_audit as runtime

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def static_root(tmp_path):
    # Syntactic fixtures only: these functions must never be executed.
    (tmp_path / "pyproject.toml").write_bytes((ROOT / "pyproject.toml").read_bytes())
    modules = {}
    for target, _ in inventory.REVIEWED_ROUTES.values():
        module, function = target.split(":")
        modules.setdefault(module, []).append(function)
    for module, functions in modules.items():
        source = tmp_path.joinpath(*module.split(".")).with_suffix(".py")
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("\n".join(f"def {name}():\n    raise AssertionError('static only')\n"
                                    for name in functions), encoding="utf-8")
    return tmp_path


def test_exact_manifest_reaches_static_route_audit(static_root):
    result = inventory.audit_published_routes(static_root)
    assert result["runtime"] == "cpython-3.13.5-only"
    assert len(result["entries"]) == 21
    assert result == inventory.audit_published_routes(static_root)
    assert result["broker_execution_allowed"] is False
    assert all(row["broker_order_write_authorized"] is False
               for row in result["entries"].values())


@pytest.mark.parametrize("requirement", [">=3.13,<3.14", "==3.13.4", "==3.13.6", "==3.13.5rc1"])
def test_broader_or_other_manifest_rejected(static_root, requirement):
    manifest = static_root / "pyproject.toml"
    manifest.write_text(manifest.read_text().replace('==3.13.5', requirement))
    with pytest.raises(ValueError, match="CPython 3.13.5"):
        inventory.audit_published_routes(static_root)


@pytest.mark.parametrize(("implementation", "version"), [
    ("cpython", (3, 13, 4, "final", 0)),
    ("cpython", (3, 13, 6, "final", 0)),
    ("cpython", (3, 13, 5, "candidate", 1)),
    ("pypy", (3, 13, 5, "final", 0)),
])
def test_wrong_runtime_denied_at_all_three_boundaries(tmp_path, monkeypatch, implementation, version):
    reported = SimpleNamespace(implementation=SimpleNamespace(name=implementation),
                               version_info=version)
    monkeypatch.setattr(inventory, "sys", reported)
    monkeypatch.setattr(runtime, "sys", reported)
    with pytest.raises(RuntimeError, match="CPython 3.13.5"):
        inventory.audit_published_routes(tmp_path)
    with pytest.raises(RuntimeError, match="CPython 3.13.5"):
        runtime.audit_critical_runtime_routes(tmp_path, {})
    with pytest.raises(RuntimeError, match="CPython 3.13.5"):
        runtime._run_worker("rfa-gate", "api", {})


def test_route_review_and_budget_not_masked_by_runtime_guard(static_root, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(runtime, "PURE_ROUTES", {**runtime.PURE_ROUTES, "unreviewed": ("x:y", "x:y")})
        with pytest.raises(ValueError, match="unreviewed runtime route"):
            runtime.audit_critical_runtime_routes(static_root, {"schema": "rfa/1"})
    with pytest.raises(ValueError, match="byte budget"):
        runtime.audit_critical_runtime_routes(static_root, {"schema": "rfa/1", "huge": "x" * (1024 * 1024 + 1)})
