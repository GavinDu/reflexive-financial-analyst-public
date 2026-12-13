"""rfa-backtest compare engine with main's pinned VectorBT and NautilusTrader 2.x."""
from __future__ import annotations

import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("vectorbt")
pytest.importorskip("nautilus_trader")

from reflexive.research.nautilus import NautilusOrderExecutionError
from rfa.backtest import apply

ROOT = Path(__file__).resolve().parents[1]


def inputs(tmp_path):
    index = pd.bdate_range("2026-04-01", periods=70, tz="UTC")
    close = pd.DataFrame({
        "SPY": np.round(np.linspace(100., 115., len(index)), 2),
        "GLD": np.round(np.linspace(120., 123., len(index)), 2),
    }, index=index)
    weights = pd.DataFrame({"SPY": [0.35, 0.25], "GLD": [0.25, 0.4]},
                           index=index[[0, 25]])
    prices, signals = tmp_path / "close.csv", tmp_path / "weights.csv"
    close.to_csv(prices)
    weights.to_csv(signals)
    return close, weights, prices, signals


def test_compare_fails_closed_when_nautilus_has_no_liquidity(tmp_path):
    # A close-only CSV has no volume, so the Nautilus leg cannot fill and
    # the whole comparison is refused rather than reported without it.
    assert version("vectorbt") == "1.2.1"
    assert version("nautilus_trader") == "2.0.0rc10"
    _, _, prices, signals = inputs(tmp_path)
    with pytest.raises(NautilusOrderExecutionError,
                       match="rejected or incompletely filled"):
        apply({"schema": "rfa/1"}, prices=prices, weights=signals,
              engine="compare", benchmark="SPY")
    cmd = [sys.executable, "scripts/rfa-backtest", "--prices", str(prices),
           "--weights", str(signals), "--benchmark", "SPY",
           "--engine", "compare"]
    process = subprocess.run(cmd, input=json.dumps({"schema": "rfa/1"}),
                             text=True, capture_output=True, cwd=ROOT, check=False)
    assert process.returncode != 0
    assert "rejected or incompletely filled" in process.stderr
    assert process.stdout == ""


def test_compare_mode_refuses_unfrozen_research_strategy(tmp_path):
    _, _, path, _ = inputs(tmp_path)
    with pytest.raises(ValueError, match="explicit frozen EOD"):
        apply({"schema": "rfa/1"}, prices=path,
              strategy="weekly-trend", engine="compare")
