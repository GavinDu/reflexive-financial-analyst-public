"""P54 skeptical quant challenger: raw CSV asset identity and research-only trust."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from rfa.backtest import apply

ROOT = Path(__file__).resolve().parents[1]


def inputs(tmp_path):
    prices = tmp_path / "prices.csv"
    weights = tmp_path / "weights.csv"
    prices.write_text(
        "timestamp,SPY,GLD\n"
        "2026-10-01,100,200\n2026-10-02,101,201\n"
        "2026-10-05,102,199\n2026-10-06,104,203\n"
    )
    weights.write_text("timestamp,SPY\n2026-10-01,0.4\n")
    return prices, weights


def test_unambiguous_backtest_remains_nonexecutable(tmp_path):
    prices, weights = inputs(tmp_path)
    out = apply({"schema": "rfa/1"}, prices=prices, weights=weights)
    assert out["backtest"]["status"] == "research_only"
    assert out["backtest"]["broker_execution_allowed"] is False
    assert out["broker_execution_allowed"] is False
    assert out["promotion_authorized"] is False
    assert out["paper_risk_on_allowed"] is False


@pytest.mark.parametrize("header", [
    "timestamp,SPY,SPY", "timestamp,SPY,GLD,SPY",
    "timestamp,SPY, SPY", "timestamp,SPY,", "timestamp,CASH,SPY",
])
def test_malformed_original_asset_headers_refused_before_pandas(tmp_path, header):
    prices, weights = inputs(tmp_path)
    prices.write_text(
        header + "\n"
        "2026-10-01,100,200,300\n2026-10-02,101,201,301\n"
        "2026-10-05,102,199,302\n2026-10-06,104,203,304\n"
    )
    with pytest.raises(ValueError, match="duplicate or noncanonical"):
        apply({"schema": "rfa/1"}, prices=prices, weights=weights)


def test_original_duplicate_weight_columns_cannot_be_pandas_renamed(tmp_path):
    prices, weights = inputs(tmp_path)
    weights.write_text("timestamp,SPY,SPY\n2026-10-01,0.2,0.2\n")
    with pytest.raises(ValueError, match="duplicate or noncanonical"):
        apply({"schema": "rfa/1"}, prices=prices, weights=weights)


@pytest.mark.parametrize("doc", [
    {"schema": "unknown/3"},
    {"schema": "rfa/1", "broker_execution_allowed": True},
    {"schema": "rfa/1", "promotion_authorized": 1},
    {"schema": "rfa/1", "paper_risk_on_allowed": "yes"},
    {"schema": "rfa/1", "execution_gate": {"broker_execution_allowed": True}},
    {"schema": "rfa/1", "execution_gate": {"paper_risk_on_allowed": 0}},
    {"schema": "rfa/1", "execution_gate": None},
    {"schema": "rfa/1", "asof": False},
    {"schema": "rfa/1", "asof": ""},
])
def test_untrusted_parent_cannot_approve_a_research_report(tmp_path, doc):
    prices, weights = inputs(tmp_path)
    with pytest.raises((ValueError, TypeError)):
        apply(doc, prices=prices, weights=weights)


@pytest.mark.parametrize("fee", [True, "5", float("nan"), float("inf"), -1])
def test_coercible_or_nonfinite_fee_rejected(tmp_path, fee):
    prices, weights = inputs(tmp_path)
    with pytest.raises(ValueError, match="cost_bps"):
        apply({"schema": "rfa/1"}, prices=prices, weights=weights,
              cost_bps=fee)


def test_original_duplicated_csv_rejected_by_python_and_cli(tmp_path):
    prices, weights = inputs(tmp_path)
    prices.write_text(
        "timestamp,SPY,SPY\n2026-10-01,100,200\n"
        "2026-10-02,101,201\n2026-10-05,102,202\n"
        "2026-10-06,103,203\n"
    )
    with pytest.raises(ValueError, match="duplicate or noncanonical"):
        apply({"schema": "rfa/1"}, prices=prices, weights=weights)
    proc = subprocess.run(
        [sys.executable, "scripts/rfa-backtest", "--prices", str(prices),
         "--weights", str(weights)],
        cwd=ROOT, input=json.dumps({"schema": "rfa/1"}),
        text=True, capture_output=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "duplicate or noncanonical" in proc.stderr


def test_intraday_csv_cannot_masquerade_as_distinct_daily_sessions(tmp_path):
    prices, weights = inputs(tmp_path)
    prices.write_text(
        "timestamp,SPY,GLD\n"
        "2026-10-01T13:00:00Z,100,200\n"
        "2026-10-01T20:00:00Z,101,201\n"
        "2026-10-02T20:00:00Z,102,199\n"
        "2026-10-05T20:00:00Z,104,203\n"
    )
    weights.write_text("timestamp,SPY\n2026-10-01T13:00:00Z,0.4\n")
    with pytest.raises(ValueError, match="one timestamp per UTC session"):
        apply({"schema": "rfa/1"}, prices=prices, weights=weights)
