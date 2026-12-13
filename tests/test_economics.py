"""Matched baseline economic screen: no look-ahead or auto promotion."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.backtest import backtest
from reflexive.research.economics import (
    baseline_targets,
    compare_net_cost_baselines,
)


@pytest.fixture
def history():
    rng = np.random.default_rng(123)
    idx = pd.bdate_range("2024-01-01", periods=440)
    return pd.DataFrame({
        "SPY": 100 * np.exp(np.cumsum(rng.normal(.0005, .012, 440))),
        "GLD": 100 * np.exp(np.cumsum(rng.normal(.0002, .008, 440))),
    }, index=idx)


def test_baseline_screen_computes_all_returns_on_identical_oos_indices(history):
    target = pd.DataFrame({"SPY": [1.0]}, index=history.index[:1])
    candidate = backtest(history, target, cost_bps=10)["returns"]
    report = compare_net_cost_baselines(
        history, candidate, benchmark="SPY", cost_bps=10,
        n_boot=120)
    assert report["matched_oos_sessions"] == len(candidate)
    assert report["positive_economic_edge_proven"] is False
    assert report["broker_execution_allowed"] is False
    assert set(report["comparisons"]) == {
        "benchmark_buy_hold", "equal_weight_buy_hold",
        "inverse_vol_rolling", "benchmark_vol_target",
    }
    # Exactly the same target+cost clock as the SPY buy-hold baseline.
    identical = report["comparisons"]["benchmark_buy_hold"]
    assert identical["paired_21_session_windows"]["mean"] == pytest.approx(0, abs=1e-11)
    assert identical["candidate_vs_baseline"] == "INCONCLUSIVE"


def test_baseline_weights_do_not_change_when_future_prices_appended(history):
    cutoff = history.index[300]
    early = baseline_targets(history.loc[:cutoff], benchmark="SPY")
    late = baseline_targets(history, benchmark="SPY")
    for method in ("inverse_vol_rolling", "benchmark_vol_target"):
        pd.testing.assert_frame_equal(
            early[method], late[method].loc[:cutoff])
        assert (early[method] >= 0).all().all()
        assert (early[method].sum(axis=1) <= 1.0000001).all()


def test_baseline_screen_uses_only_candidate_oos_dates(history):
    candidate = backtest(
        history, pd.DataFrame({"SPY": [0.6]}, index=history.index[:1]),
        cost_bps=5)["returns"].iloc[-100:]
    report = compare_net_cost_baselines(history, candidate, n_boot=50)
    assert report["matched_oos_sessions"] == 100
    for comp in report["comparisons"].values():
        assert comp["baseline"]["n_oos_sessions"] == 100
        assert comp["paired_21_session_windows"]["n_folds"] == 4
        assert "INCONCLUSIVE" in comp["candidate_vs_baseline"]


def test_baseline_unavailable_asset_and_unknown_return_timestamp_fail_closed(history):
    with pytest.raises(ValueError):
        baseline_targets(history, benchmark="UNKNOWN")
    bad = pd.Series([0.1], index=[history.index[-1] + pd.Timedelta(days=10)])
    with pytest.raises(ValueError, match="candidate"):
        compare_net_cost_baselines(history, bad)


def test_net_cost_comparison_does_not_stitch_disconnected_oos_sessions(history):
    target = pd.DataFrame({"SPY": [1.0]}, index=history.index[:1])
    returns = backtest(history, target, cost_bps=5)["returns"].iloc[100:240]
    with pytest.raises(ValueError, match="contiguous"):
        compare_net_cost_baselines(history, returns.drop(returns.index[40]))
