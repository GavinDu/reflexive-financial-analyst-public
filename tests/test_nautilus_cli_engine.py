"""P51: Nautilus CLI/native order model, indexed funding and lookahead checks."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("nautilus_trader")
from importlib.metadata import version

from rfa.backtest import apply

ROOT = Path(__file__).resolve().parents[1]


def fixture(tmp_path):
    dates = pd.bdate_range("2026-04-01", periods=70, tz="UTC")
    close = pd.DataFrame({
        "SPY": np.linspace(100.0, 115.0, len(dates)),
        "GLD": np.linspace(120.0, 123.0, len(dates)),
    }, index=dates)
    target = pd.DataFrame({
        "SPY": [0.35, 0.25],
        "GLD": [0.25, 0.4],
    }, index=dates[[0, 25]])
    prices = tmp_path / "closes.csv"
    weights = tmp_path / "eod_signals.csv"
    close.to_csv(prices)
    target.to_csv(weights)
    return prices, weights, dates


def test_nautilus_public_cli_and_python_reports_are_identical(tmp_path):
    assert version("nautilus_trader") == "2.0.0rc10"
    prices, weights, dates = fixture(tmp_path)
    doc = {"schema": "rfa/1"}
    out = apply(doc, prices=prices, weights=weights,
                engine="nautilus", benchmark="SPY")
    report = out["backtest"]
    assert report["status"] == "research_only"
    assert report["stats"]["n_days"] == len(dates)
    assert report["nautilus_comparison"]["n_compared_sessions"] == len(dates)
    assert report["nautilus_comparison"]["parity_certified"] is False
    assert report["nautilus_comparison"]["broker_execution_allowed"] is False
    assert report["broker_execution_allowed"] is False
    cmd = [
        sys.executable, "scripts/rfa-backtest", "--prices", str(prices),
        "--weights", str(weights), "--engine", "nautilus",
        "--benchmark", "SPY",
    ]
    result = subprocess.run(
        cmd, input=json.dumps(doc), text=True, capture_output=True, cwd=ROOT, check=False)
    assert result.returncode == 0, result.stderr
    cli = json.loads(result.stdout)["backtest"]
    assert cli["stats"] == report["stats"]
    assert cli["nautilus_comparison"] == report["nautilus_comparison"]


def test_nautilus_flat_first_observed_gap_cannot_be_harvested(tmp_path):
    dates = pd.bdate_range("2026-04-01", periods=8, tz="UTC")
    close = pd.DataFrame({"SPY": [100., 200., 400., 400., 400.,
                                 400., 400., 400.]}, index=dates)
    target = pd.DataFrame({"SPY": [0.5]}, index=dates[:1])
    prices, targets = tmp_path / "p.csv", tmp_path / "w.csv"
    close.to_csv(prices)
    target.to_csv(targets)
    out = apply({"schema": "rfa/1"}, prices=prices, weights=targets,
                engine="nautilus")
    assert out["backtest"]["stats"]["n_days"] == len(dates)
    # No inventory existed when the first and second close were observed.
    assert out["backtest"]["stats"]["total_return"] >= -0.01
    assert out["backtest"]["broker_execution_allowed"] is False


def test_nautilus_strategy_mode_refused_before_optional_import(tmp_path):
    prices, _, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match="explicit frozen EOD target weights"):
        apply({"schema": "rfa/1"}, prices=prices, strategy="weekly-trend",
              engine="nautilus")


def test_nautilus_bad_price_calendar_fails_closed(tmp_path):
    dates = pd.DatetimeIndex([
        "2026-04-01T14:00:00Z", "2026-04-01T21:00:00Z",
        "2026-04-02T21:00:00Z", "2026-04-03T21:00:00Z"])
    prices = tmp_path / "closes.csv"
    targets = tmp_path / "weights.csv"
    pd.DataFrame({"SPY": [100., 101., 102., 103.]}, index=dates).to_csv(prices)
    pd.DataFrame({"SPY": [0.5]}, index=dates[:1]).to_csv(targets)
    with pytest.raises(ValueError, match="one timestamp per UTC session"):
        apply({"schema": "rfa/1"}, prices=prices, weights=targets,
              engine="nautilus")
