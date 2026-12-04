"""Import-level CLI safety inventory; imports are not runtime execution evidence."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_cli_wiring_audit_has_no_critical_bypasses():
    result = subprocess.run(
        [sys.executable, "scripts/audit_wiring.py", "--check"],
        cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr + result.stdout
    report = json.loads(result.stdout)
    assert report["passed"] is True
    assert report["entrypoint_count"] >= 20
    assert report["console_entrypoints"]["rfa-allocate"]["handler"].endswith(
        ":allocate_main")
    assert all(check["passed"] for check in report["checks"])


def test_audit_does_not_mislabel_unexposed_research_as_dead():
    result = subprocess.run(
        [sys.executable, "scripts/audit_wiring.py"],
        cwd=ROOT, capture_output=True, text=True, check=True)
    report = json.loads(result.stdout)
    assert report["method"].startswith("AST import reachability")
    assert any("NOT necessarily dead" in s for s in report["limitations"])
    for name in ("reflexive.bayes.calibrate",
                 "reflexive.research.hidden.effectiveness"):
        assert report["research_capability_visibility"][name]["exists"]


def test_rfa_public_pipeline_has_no_direct_broker_sdk_or_order_submission():
    import ast

    banned_roots = {
        "ib_insync", "ibapi", "alpaca", "ccxt", "tradier",
        "robin_stocks", "binance",
    }
    banned_methods = {
        "submit_order", "place_order", "send_order", "create_market_order",
        "send_market_order", "execute_trade",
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
