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
        "assert version('pgmpy') == '1.1.2'; "
        "from pgmpy.factors.discrete import TabularCPD; "
        "from pgmpy.inference import CausalInference, VariableElimination; "
        "from pgmpy.models import DiscreteBayesianNetwork"
    )


def test_pgmpy_source_commit_is_pinned_in_manifest() -> None:
    manifest = Path(__file__).resolve().parent.parent / "pyproject.toml"
    text = manifest.read_text(encoding="utf-8")
    assert (
        "pgmpy @ git+https://github.com/pgmpy/pgmpy.git@"
        "9f61170f42cbbe72b597823c236c53cd46fae7f8"
    ) in text

def test_pandas_supported_utc_timestamp_api_with_warnings_as_errors() -> None:
    # The supported API is warning-free; this does NOT certify the upstream
    # NautilusTrader 1.231.0 Timestamp.utcnow() implementation.
    _run_strict(
        "from importlib.metadata import version; "
        "assert version('pandas') == '3.1.2'; "
        "import pandas as pd; "
        "assert pd.Timestamp.now('UTC').tzinfo is not None"
    )
