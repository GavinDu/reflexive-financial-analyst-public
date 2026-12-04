"""Regression coverage for legacy import warning policy and registry exports."""

import subprocess
import sys
from pathlib import Path

from reflexive.research import registry, risk


def test_legacy_facade_preserves_strict_warning_policy():
    root = Path(__file__).resolve().parents[1]
    script = """
import warnings
import reflexive_macro_strategy

try:
    warnings.warn("strict warning sentinel", UserWarning)
except UserWarning:
    pass
else:
    raise AssertionError("legacy facade suppressed a strict warning")
"""
    subprocess.run(
        [sys.executable, "-W", "error", "-c", script],
        cwd=root,
        check=True,
    )


def test_registry_risk_report_compatibility_export():
    assert registry.risk_report is risk.risk_report
