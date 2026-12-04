"""P33 challenger: never obtain a screening verdict by dropping bad baselines."""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.economics import (
    baseline_targets, compare_net_cost_baselines,
)


@pytest.fixture
def prices():
    rng = np.random.default_rng(91)
    index = pd.bdate_range("2020-01-01", periods=380)
    return pd.DataFrame({
        "SPY": 100 * np.exp(np.cumsum(rng.normal(0, .01, len(index)))),
        "GLD": 150 * np.exp(np.cumsum(rng.normal(0, .008, len(index)))),
    }, index=index)


@pytest.mark.parametrize("bad", ["nan", "zero", "negative", "infinite"])
def test_invalid_price_session_blocks_entire_baseline_ladder(prices, bad):
    close = prices.copy()
    close.loc[close.index[180], "GLD"] = {
        "nan": float("nan"), "zero": 0.0,
        "negative": -1.0, "infinite": float("inf"),
    }[bad]
    with pytest.raises(ValueError, match="incomplete or invalid baseline"):
        baseline_targets(close)
    candidate = pd.Series(0.0, index=close.index[-200:])
    with pytest.raises(ValueError, match="incomplete or invalid baseline"):
        compare_net_cost_baselines(close, candidate, n_boot=20)


def test_zero_variance_baseline_not_selectively_omitted(prices):
    close = prices.copy()
    close["GLD"] = 100.0
    with pytest.raises(ValueError, match="degenerate or unestimable"):
        baseline_targets(close)
    with pytest.raises(ValueError, match="degenerate or unestimable"):
        compare_net_cost_baselines(
            close, pd.Series(0.0, index=close.index[-200:]), n_boot=20)


def test_missing_rolling_benchmark_history_is_not_reported_as_partial_ladder(prices):
    with pytest.raises(ValueError, match="incomplete or invalid baseline"):
        baseline_targets(prices.iloc[:40], lookback=63)


@pytest.mark.parametrize("value", [-1.0000001, -1.5])
def test_impossible_more_than_total_loss_refused(prices, value):
    candidate = pd.Series(0.001, index=prices.index[-180:])
    candidate.iloc[10] = value
    with pytest.raises(ValueError, match="finite chronological returns"):
        compare_net_cost_baselines(prices, candidate, n_boot=20)


@pytest.mark.parametrize("value", ["0.001", True])
def test_coercible_or_boolean_return_labels_rejected(prices, value):
    candidate = pd.Series([value] * 180, index=prices.index[-180:])
    with pytest.raises(ValueError, match="numeric observed net returns"):
        compare_net_cost_baselines(prices, candidate, n_boot=20)


def test_cash_is_not_a_benchmark_and_never_a_return_stream(prices):
    close = prices.copy()
    close["CASH"] = 1.0
    with pytest.raises(ValueError, match="incomplete or invalid baseline"):
        baseline_targets(close, benchmark="CASH")
    close.iloc[-1, close.columns.get_loc("CASH")] = 1.01
    with pytest.raises(ValueError, match="CASH cannot carry"):
        baseline_targets(close)


@pytest.mark.parametrize("bad", [True, 0, -1, 1.5])
def test_invalid_bootstrap_or_cost_policy_fails(prices, bad):
    candidate = pd.Series(0.001, index=prices.index[-200:])
    if isinstance(bad, bool) or isinstance(bad, int):
        with pytest.raises(ValueError, match="positive integer"):
            compare_net_cost_baselines(prices, candidate, n_boot=bad)
    else:
        with pytest.raises(ValueError, match="cost_bps"):
            compare_net_cost_baselines(prices, candidate, cost_bps=bad if bad == -1 else float("inf"))
