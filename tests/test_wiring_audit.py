"""Import-level CLI safety inventory; imports are not runtime execution evidence."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_cli_wiring_audit_has_no_critical_bypasses():
    result = subprocess.run(
        [sys.executable, "scripts/audit_wiring.py", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    
        check=False,)
    assert result.returncode == 0, result.stderr + result.stdout
    report = json.loads(result.stdout)
    assert report["passed"] is True
    assert report["entrypoint_count"] >= 20
    assert report["console_entrypoints"]["rfa-allocate"]["handler"].endswith(
        ":allocate_main"
    )
    assert all(check["passed"] for check in report["checks"])


def test_audit_does_not_mislabel_unexposed_research_as_dead():
    result = subprocess.run(
        [sys.executable, "scripts/audit_wiring.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(result.stdout)
    assert report["method"].startswith("AST import reachability")
    assert any("NOT necessarily dead" in s for s in report["limitations"])
    for name in (
        "reflexive.bayes.calibrate",
        "reflexive.research.hidden.effectiveness",
    ):
        assert report["research_capability_visibility"][name]["exists"]


def test_rfa_public_pipeline_has_no_direct_broker_sdk_or_order_submission():
    import ast

    banned_roots = {
        "ib_insync",
        "ibapi",
        "alpaca",
        "ccxt",
        "tradier",
        "robin_stocks",
        "binance",
    }
    banned_methods = {
        "submit_order",
        "place_order",
        "send_order",
        "create_market_order",
        "send_market_order",
        "execute_trade",
    }
    for path in sorted((ROOT / "rfa").rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for part in node.names:
                    assert part.name.split(".")[0] not in banned_roots, path
            if isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in banned_roots, path
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute):
                    assert node.func.attr not in banned_methods, path
                if isinstance(node.func, ast.Name):
                    assert node.func.id not in banned_methods, path


def test_injected_broker_sdk_and_write_call_trigger_fail_closed_scan():
    import ast

    module = _load_audit_module()
    _broker_write_violations = module._broker_write_violations
    _rfa_broker_write_checks = module._rfa_broker_write_checks

    injected = ast.parse(
        "import ib_insync\ndef fake():\n    return submit_order({'symbol': 'SPY'})\n"
    )
    evidence = _broker_write_violations(injected)
    assert "broker_sdk_import:ib_insync" in evidence
    assert "broker_write_call:submit_order" in evidence
    result = _rfa_broker_write_checks({"rfa.forged_entry": injected})
    assert len(result) == 1
    assert result[0]["passed"] is False
    assert result[0]["violations"] == evidence


def test_every_script_reports_canonical_source_path_without_permission_claim():
    report = _load_audit_module().report

    inventory = report()
    assert inventory["passed"] is True
    for name, entry in inventory["console_entrypoints"].items():
        assert entry["source_path"].endswith(".py"), name
        assert entry["broker_write_permission"] == "not_attested_by_static_import_scan"


def _load_audit_module():
    # scripts/ contains entrypoint files, but is intentionally not
    # an installed Python package. Load exactly the local reviewed path.
    import importlib.util

    path = ROOT / "scripts" / "audit_wiring.py"
    spec = importlib.util.spec_from_file_location("rfa_cli_audit_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
