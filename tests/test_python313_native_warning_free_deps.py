"""Fail closed on import-time warnings and supported UTC clock APIs in Python 3.13.

Run imports in fresh Python processes: module caching can otherwise hide
third-party import warnings during the original pytest run.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def _run_strict(code: str) -> None:
    result = subprocess.run(
        [sys.executable, "-W", "error", "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_pgmpy_inference_imports_with_warnings_as_errors() -> None:
    _run_strict(
        "from importlib.metadata import version; "
        "assert version('pgmpy') == '1.0.0'; "
        "from pgmpy.factors.discrete import TabularCPD; "
        "from pgmpy.inference import CausalInference, VariableElimination; "
        "from pgmpy.models import DiscreteBayesianNetwork"
    )


def test_pgmpy_100_upstream_escape_repair_is_hash_verified() -> None:
    repair = (
        Path(__file__).resolve().parent.parent
        / "scripts" / "patch_pgmpy_1_0_0_invalid_escape.py"
    )
    result = subprocess.run(
        [sys.executable, str(repair), "--check"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_pandas_supported_utc_timestamp_api_with_warnings_as_errors() -> None:
    # The supported API is warning-free; this does NOT certify the upstream
    # NautilusTrader 1.231.0 Timestamp.utcnow() implementation.
    _run_strict(
        "from importlib.metadata import version; "
        "assert version('pandas') == '3.1.0'; "
        "import pandas as pd; "
        "assert pd.Timestamp.now('UTC').tzinfo is not None"
    )
