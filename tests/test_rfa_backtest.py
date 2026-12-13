"""Public RFA research CLI delegates to the canonical reflexive engines."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rfa.backtest import apply

ROOT = Path(__file__).resolve().parents[1]


def _price_file(tmp_path):
    dates = pd.bdate_range("2020-01-01", periods=320)
    close = pd.DataFrame({
        "SPY": 100 * np.exp(0.0005 * np.arange(len(dates))),
        "TLT": 110 * np.exp(0.0002 * np.arange(len(dates))),
        "GLD": 120 * np.exp(0.0003 * np.arange(len(dates))),
    }, index=dates)
    path = tmp_path / "prices.csv"
    close.to_csv(path)
    return path, dates


def test_weight_csv_delegates_to_backtest_and_never_promotes(tmp_path):
    prices, dates = _price_file(tmp_path)
    signals = pd.DataFrame({"SPY": [1.0], "TLT": [0.0]},
                           index=dates[:1])
    target_path = tmp_path / "targets.csv"
    signals.to_csv(target_path)
    doc = apply({"schema": "rfa/1"}, prices=prices, weights=target_path)
    bt = doc["backtest"]
    assert bt["status"] == "research_only"
    assert bt["engine"] == "vectorized_eod_signal_next_observed_close_fill"
    assert bt["stats"]["n_days"] == 320
    assert not bt["promotion_authorized"]
    assert not bt["broker_execution_allowed"]
    assert bt["benchmark"]["ticker"] == "SPY"


def test_strategy_walkforward_requires_point_in_time_price_vintages(tmp_path):
    # Main's state builder refuses strategies on an unattested CSV snapshot:
    # a plain price file has no per-observation vintages.
    prices, _ = _price_file(tmp_path)
    with pytest.raises(ValueError, match="per-observation price vintages"):
        apply({"schema": "rfa/1"}, prices=prices,
              strategy="weekly-trend", train_days=252, test_days=34)


def test_undefined_ratios_are_reported_as_none_not_nan(tmp_path):
    prices, dates = _price_file(tmp_path)
    weights = tmp_path / "weights.csv"
    pd.DataFrame({"SPY": [0.5]}, index=dates[:1]).to_csv(weights)
    risk = apply({"schema": "rfa/1"}, prices=prices, weights=weights)["backtest"]["risk"]
    assert risk["sortino"] is None
    assert "sortino" in risk["undefined_metrics"]


def test_cli_json_contract_and_future_asof_guard(tmp_path):
    prices, dates = _price_file(tmp_path)
    signals = pd.DataFrame({"SPY": [0.5]}, index=dates[:1])
    weights = tmp_path / "weights.csv"
    signals.to_csv(weights)
    cmd = [sys.executable, "scripts/rfa-backtest", "--prices", str(prices),
           "--weights", str(weights), "--cost-bps", "10"]
    run = subprocess.run(cmd, cwd=ROOT, input=json.dumps({"schema": "rfa/1"}),
                         text=True, capture_output=True, check=True)
    result = json.loads(run.stdout)
    assert result["schema"] == "rfa/1"
    assert result["backtest"]["stats"]["n_days"] == 320
    with pytest.raises(ValueError, match="later than document asof"):
        apply({"schema": "rfa/1", "asof": "2018-01-01"},
              prices=prices, weights=weights)


def test_no_in_sample_strategy_promises(tmp_path):
    prices, dates = _price_file(tmp_path)
    with pytest.raises(ValueError, match="exactly one"):
        apply({"schema": "rfa/1"}, prices=prices)
    with pytest.raises(ValueError, match="sorted"):
        bad = tmp_path / "bad.csv"
        pd.DataFrame({"SPY": [100, 110]}, index=[dates[1], dates[0]]).to_csv(bad)
        apply({"schema": "rfa/1"}, prices=bad, strategy="weekly-trend")


def test_backtest_stores_exact_input_hashes_and_rejects_mutated_data(tmp_path):
    from reflexive.research.provenance import verify_manifest

    prices, dates = _price_file(tmp_path)
    targets = tmp_path / "targets.csv"
    pd.DataFrame({"SPY": [1.0]}, index=dates[:1]).to_csv(targets)
    result = apply({"schema": "rfa/1"}, prices=prices,
                   weights=targets, manifest_dir=tmp_path / "manifests")
    recorded = result["backtest"]["provenance"]
    assert recorded["manifest_sha256"]
    assert recorded["point_in_time_vendor_data_verified"] is False
    stored = json.loads(Path(recorded["manifest_path"]).read_text())
    verify_manifest(stored)
    targets.write_text("date,SPY\n2020-01-01,0.0\n")
    with pytest.raises(ValueError, match="source file changed"):
        verify_manifest(stored)


def test_degenerate_synthetic_prices_block_baseline_not_research_backtest(tmp_path):
    prices, dates = _price_file(tmp_path)
    targets = tmp_path / "targets.csv"
    pd.DataFrame({"SPY": [1.0]}, index=dates[:1]).to_csv(targets)
    report = apply({"schema": "rfa/1"}, prices=prices, weights=targets)
    screen = report["backtest"]["economic_baseline_screen"]
    assert report["backtest"]["status"] == "research_only"
    assert report["backtest"]["stats"]["n_days"] == len(dates)
    assert screen["status"] == "blocked_incomplete_baselines"
    assert screen["screening_verdict"] == "INCONCLUSIVE"
    assert screen["comparisons"] == {}
    assert screen["reason_codes"] == ["economic_baselines_incomplete"]
    assert screen["positive_economic_edge_proven"] is False
    assert screen["promotion_authorized"] is False
    assert screen["broker_execution_allowed"] is False


def test_negative_cash_sleeve_does_not_masquerade_as_funding():
    from reflexive.research.backtest import backtest_from_returns
    dates = pd.bdate_range("2026-01-01", periods=3)
    returns = pd.DataFrame({"SPY": [0.0, 0.01, -0.01],
                            "CASH": [0.0, 0.0, 0.0]}, index=dates)
    target = pd.DataFrame({"SPY": [0.2, 0.2, 0.2],
                           "CASH": [-0.1, -0.1, -0.1]}, index=dates)
    # Gross exposure and net weights appear legal, but an explicit short
    # CASH column is unmodeled borrowing rather than a real cash sleeve.
    with pytest.raises(ValueError, match="negative explicit CASH"):
        backtest_from_returns(returns, target, risk_free=0.05)
