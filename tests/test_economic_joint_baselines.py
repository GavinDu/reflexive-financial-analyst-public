"""P36: joint practical-benchmark screen with synchronized uncertainty.

The positive synthetic examples deliberately do NOT establish alpha or
authorize paper risk-on or brokerage. This is an anti-selection safety test.
"""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.backtest import backtest
from reflexive.research.economics import (
    compare_net_cost_baselines,
    simultaneous_benchmark_bootstrap,
)


def test_synchronized_joint_bounds_can_beat_all_only_on_complete_strong_signal():
    vector = {
        "buy_hold": np.full(24, 0.010),
        "inverse_vol": np.full(24, 0.020),
        "vol_target": np.full(24, 0.005),
    }
    result = simultaneous_benchmark_bootstrap(vector, n_boot=250)
    assert result["verdict"] == "BETTER_THAN_ALL_NUMERICALLY"
    assert set(result["simultaneous_lower_95_by_baseline"]) == set(vector)
    assert min(result["simultaneous_lower_95_by_baseline"].values()) > 0
    assert result["economically_validated"] is False
    assert result["promotion_authorized"] is False
    assert result["broker_execution_allowed"] is False
    assert result == simultaneous_benchmark_bootstrap(vector, n_boot=250)


def test_simultaneous_lower_bound_never_exceeds_observed_fold_mean():
    rng = np.random.default_rng(21)
    series = rng.normal(0.02, 0.004, 28)
    result = simultaneous_benchmark_bootstrap({"a": series}, n_boot=250)
    lower = result["simultaneous_lower_95_by_baseline"]["a"]
    assert lower <= result["mean_improvement_by_baseline"]["a"]
    assert result["simultaneous_95_max_error"] >= 0


def test_one_benchmark_defeats_candidate_even_if_others_look_exceptional():
    result = simultaneous_benchmark_bootstrap({
        "weak_baseline": np.full(24, 0.4),
        "strong_baseline": np.full(24, -0.001),
    }, n_boot=250)
    assert result["verdict"] == "INCONCLUSIVE"
    assert result["simultaneous_lower_95_by_baseline"]["strong_baseline"] < 0


def test_identical_benchmarks_preserve_perfect_cross_baseline_correlation():
    rng = np.random.default_rng(13)
    series = rng.normal(loc=0.02, scale=0.001, size=32)
    twice = simultaneous_benchmark_bootstrap({
        "a": series, "b": series.copy(),
    }, n_boot=250)
    one = simultaneous_benchmark_bootstrap({"a": series}, n_boot=250)
    assert twice["simultaneous_lower_95_by_baseline"]["a"] == pytest.approx(
        twice["simultaneous_lower_95_by_baseline"]["b"])
    assert twice["simultaneous_lower_95_by_baseline"]["a"] == pytest.approx(
        one["simultaneous_lower_95_by_baseline"]["a"])


@pytest.mark.parametrize("payload", [
    {"a": np.ones(24), "b": np.ones(23)},
    {"a": np.array([0.001] * 23 + [float("nan")])},
    {"a": np.array([0.001] * 23 + [float("inf")])},
    {"a": np.array(["0.01"] * 24)},
    {"a": np.array([True] * 24)},
    {"a": np.ones((24, 1))},
    {"": np.ones(24)},
    {},
])
def test_bad_alignment_or_coercion_never_delivers_a_joint_verdict(payload):
    with pytest.raises(ValueError, match="joint bootstrap"):
        simultaneous_benchmark_bootstrap(payload)


@pytest.mark.parametrize("settings", [
    {"block": 0}, {"block": 33}, {"block": True},
    {"n_boot": 0}, {"n_boot": True}, {"seed": -1},
])
def test_invalid_joint_resampling_contract_rejected(settings):
    with pytest.raises(ValueError, match="joint bootstrap"):
        simultaneous_benchmark_bootstrap({"a": np.ones(32)}, **settings)


def test_zero_direct_folds_have_json_safe_undetermined_means():
    result = simultaneous_benchmark_bootstrap({"a": np.array([])})
    assert result["mean_improvement_by_baseline"] == {"a": None}
    assert result["simultaneous_lower_95_by_baseline"] is None
    assert result["verdict"] == "INCONCLUSIVE"


def test_small_folds_or_small_bootstrap_counts_are_inconclusive():
    small = simultaneous_benchmark_bootstrap({"a": np.full(7, 0.2)})
    assert small["verdict"] == "INCONCLUSIVE"
    assert small["reason_codes"] == ["too_few_nonoverlapping_folds"]
    weak = simultaneous_benchmark_bootstrap({
        "a": np.full(24, 0.2)}, n_boot=50)
    assert weak["verdict"] == "INCONCLUSIVE"
    assert weak["simultaneous_lower_95_by_baseline"] is None
    assert weak["reason_codes"] == ["too_few_bootstrap_replicates"]


@pytest.fixture
def prices():
    rng = np.random.default_rng(72)
    ix = pd.bdate_range("2020-01-01", periods=470)
    return pd.DataFrame({
        "SPY": 100 * np.exp(np.cumsum(rng.normal(0, .01, len(ix)))),
        "GLD": 150 * np.exp(np.cumsum(rng.normal(0, .012, len(ix)))),
    }, index=ix)


def test_matched_oos_returns_report_joint_family_without_promotion(prices):
    candidate = backtest(
        prices, pd.DataFrame({"SPY": [1.0]}, index=prices.index[:1]),
        cost_bps=5)["returns"].iloc[-210:]
    result = compare_net_cost_baselines(prices, candidate, n_boot=250)
    joint = result["candidate_vs_best_practical"]
    assert joint["n_baselines"] == 4
    assert joint["n_folds"] == 10
    assert joint["n_unscored_oos_sessions"] == 0
    assert joint["complete_21_session_coverage"] is True
    assert joint["verdict"] == "INCONCLUSIVE"
    assert set(joint["baseline_names"]) == set(result["comparisons"])
    assert result["positive_economic_edge_proven"] is False
    assert not result["promotion_authorized"]
    assert not result["broker_execution_allowed"]


def test_too_short_oos_study_fails_explicitly_before_json_report(prices):
    series = pd.Series(0.01, index=prices.index[-19:])
    with pytest.raises(ValueError, match="21-session comparison"):
        compare_net_cost_baselines(prices, series, n_boot=250)


def test_partial_final_month_cannot_be_used_to_claim_joint_superiority(prices):
    candidate = pd.Series(0.03, index=prices.index[-211:])
    result = compare_net_cost_baselines(prices, candidate, n_boot=250)
    joint = result["candidate_vs_best_practical"]
    assert joint["n_folds"] == 10
    assert joint["n_unscored_oos_sessions"] == 1
    assert joint["complete_21_session_coverage"] is False
    assert joint["verdict"] == "INCONCLUSIVE"
    assert joint["simultaneous_lower_95_by_baseline"] is None
    assert "incomplete_final_21_session_oos_window" in joint["reason_codes"]
    assert result["positive_economic_edge_proven"] is False
    assert result["broker_execution_allowed"] is False
