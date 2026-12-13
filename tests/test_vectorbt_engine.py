"""Optional pinned VectorBT 1.2.1 integration through the public rfa-backtest route."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("vectorbt")
from importlib.metadata import version

from reflexive.research.vectorbt_engine import run_vectorbt_backtest
from rfa.backtest import apply

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def frames():
    ix = pd.bdate_range("2026-08-03", periods=84, tz="UTC")
    close = pd.DataFrame({
        "SPY": 100 * np.exp(np.linspace(0, 0.1, len(ix))),
        "GLD": 110 * np.exp(np.linspace(0, -0.02, len(ix))),
    }, index=ix)
    signals = pd.DataFrame({"SPY": [.65, .3], "GLD": [.2, .4]},
                           index=ix[[0, 30]])
    return close, signals


def test_pinned_vectorbt_can_replay_real_orders_without_trade_authority(frames):
    assert version("vectorbt") == "1.2.1"
    out = run_vectorbt_backtest(*frames)
    assert len(out["returns"]) == 84
    assert out["stats"]["n_orders"] >= 2
    assert out["equity"].iloc[0] == pytest.approx(1.0)
    assert out["vectorbt_comparison"]["n_compared_sessions"] == 84
    assert out["vectorbt_comparison"]["parity_certified"] is False
    assert out["promotion_authorized"] is False
    assert out["broker_execution_allowed"] is False


def test_no_first_gap_harvest_or_same_close_signal_fill():
    idx = pd.bdate_range("2026-07-06", periods=5, tz="UTC")
    close = pd.DataFrame({"SPY": [100.0, 200.0, 400.0, 400.0, 400.0]},
                         index=idx)
    targets = pd.DataFrame({"SPY": [1.0]}, index=idx[:1])
    report = run_vectorbt_backtest(close, targets, cost_bps=0)
    r = report["returns"]
    assert r.iloc[0] == pytest.approx(0)
    assert r.iloc[1] == pytest.approx(0)
    assert r.iloc[2] == pytest.approx(1)
    assert report["broker_execution_allowed"] is False


def test_deterministic_results_and_close_based_not_venue_fills(frames):
    a = run_vectorbt_backtest(*frames)
    b = run_vectorbt_backtest(*frames)
    pd.testing.assert_series_equal(a["returns"], b["returns"])
    assert a["vectorbt_comparison"] == b["vectorbt_comparison"]
    assert a["model_only"] is True


def test_vectorbt_api_and_cli_share_original_research_contract(frames, tmp_path):
    close, target = frames
    prices = tmp_path / "prices.csv"
    weights = tmp_path / "weights.csv"
    close.to_csv(prices)
    target.to_csv(weights)
    direct = apply({"schema": "rfa/1"}, prices=prices, weights=weights,
                   engine="vectorbt", benchmark="SPY")
    assert direct["backtest"]["status"] == "research_only"
    assert direct["backtest"]["engine"].startswith("vectorbt")
    assert direct["backtest"]["vectorbt_comparison"]["parity_certified"] is False
    assert direct["backtest"]["broker_execution_allowed"] is False
    command = [sys.executable, "scripts/rfa-backtest",
               "--prices", str(prices), "--weights", str(weights),
               "--benchmark", "SPY", "--engine", "vectorbt"]
    process = subprocess.run(
        command, cwd=ROOT, input=json.dumps({"schema": "rfa/1"}),
        capture_output=True, text=True, check=True)
    cli = json.loads(process.stdout)["backtest"]
    assert cli["stats"] == direct["backtest"]["stats"]
    assert cli["vectorbt_comparison"] == direct["backtest"]["vectorbt_comparison"]


def test_vectorbt_strategy_mode_cannot_misrepresent_walkforward(frames, tmp_path):
    close, _ = frames
    path = tmp_path / "close.csv"
    close.to_csv(path)
    with pytest.raises(ValueError, match="explicit frozen EOD target"):
        apply({"schema": "rfa/1"}, prices=path,
              strategy="weekly-trend", engine="vectorbt")


@pytest.mark.parametrize("affected", ["nav", "returns"])
def test_native_vectorbt_wrong_session_labels_cannot_be_relabeled_as_source(
        frames, monkeypatch, affected):
    # Exercise a real native order model while injecting a same-length
    # but WRONG native index. Relabeling the output would hide this defect.
    import vectorbt as vbt

    original = vbt.Portfolio.from_orders

    class Mislabeled:
        def __init__(self, portfolio):
            self.portfolio = portfolio

        def value(self):
            result = self.portfolio.value().copy()
            if affected == "nav":
                result.index = result.index[::-1]
            return result

        def returns(self):
            result = self.portfolio.returns().copy()
            if affected == "returns":
                result.index = result.index[::-1]
            return result

        @property
        def orders(self):
            return self.portfolio.orders

    def wrong_index(*args, **kwargs):
        return Mislabeled(original(*args, **kwargs))

    monkeypatch.setattr(vbt.Portfolio, "from_orders", wrong_index)
    close, weights = frames
    with pytest.raises(ValueError, match="vectorbt native .* session index differs"):
        run_vectorbt_backtest(close, weights)
