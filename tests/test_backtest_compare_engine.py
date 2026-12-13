"""P60 installed Python 3.12 pinned VectorBT/NautilusTrader comparison."""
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

from reflexive.research.engine_comparison import run_engine_comparison
from rfa.backtest import apply

ROOT = Path(__file__).resolve().parents[1]


def inputs(tmp_path):
    index = pd.bdate_range("2026-04-01", periods=70, tz="UTC")
    close = pd.DataFrame({
        "SPY": np.linspace(100., 115., len(index)),
        "GLD": np.linspace(120., 123., len(index)),
    }, index=index)
    weights = pd.DataFrame({"SPY": [0.35, 0.25], "GLD": [0.25, 0.4]},
                           index=index[[0, 25]])
    prices, signals = tmp_path / "close.csv", tmp_path / "weights.csv"
    close.to_csv(prices)
    weights.to_csv(signals)
    return close, weights, prices, signals


def test_research_triangulation_has_all_engine_outputs_without_trade_permission(tmp_path):
    assert version("vectorbt") == "1.2.1"
    assert version("nautilus_trader") == "2.0.0rc10"
    close, target, prices, signals = inputs(tmp_path)
    out = apply({"schema": "rfa/1"}, prices=prices, weights=signals,
                engine="compare", benchmark="SPY")
    report = out["backtest"]
    match = report["multi_engine_comparison"]
    assert report["status"] == "research_only"
    assert report["engine"] == "tri_engine_canonical_vectorbt_nautilus_same_frozen_eod"
    assert report["economic_baseline_report_engine"] == "canonical_only"
    assert set(match["included_engines"]) == {"canonical", "vectorbt", "nautilus"}
    assert len(match["comparison_pairs"]) == 3
    assert match["n_matched_sessions"] == len(close)
    assert match["modeled_order_counts"]["vectorbt"] > 0
    assert match["modeled_order_counts"]["nautilus"] > 0
    assert match["parity_certified"] is False
    assert match["broker_execution_allowed"] is False
    assert report["broker_execution_allowed"] is False
    assert out["paper_risk_on_allowed"] is False
    assert match["candidate_oos_verified"] is False
    assert match["vendor_pit_verified"] is False

    api = run_engine_comparison(close, target)
    assert api["comparison"]["comparison_pairs"] == match["comparison_pairs"]

    cmd = [sys.executable, "scripts/rfa-backtest", "--prices", str(prices),
           "--weights", str(signals), "--benchmark", "SPY",
           "--engine", "compare"]
    process = subprocess.run(cmd, input=json.dumps({"schema": "rfa/1"}),
                             text=True, capture_output=True, cwd=ROOT, check=False)
    assert process.returncode == 0, process.stderr
    cli = json.loads(process.stdout)["backtest"]
    assert cli["multi_engine_comparison"] == match
    assert cli["stats"] == report["stats"]
    assert cli["broker_execution_allowed"] is False


def test_compare_mode_refuses_unfrozen_research_strategy(tmp_path):
    _, _, path, _ = inputs(tmp_path)
    with pytest.raises(ValueError, match="explicit frozen EOD"):
        apply({"schema": "rfa/1"}, prices=path,
              strategy="weekly-trend", engine="compare")
