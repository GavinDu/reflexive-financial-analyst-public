"""Conditional scenarios must never manufacture support from zero-weight rows."""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.distributions import scenario_mixture


@pytest.mark.parametrize("weights", [[0., 0., 0., 0., 0.], [0., 0., 1., 0., 0.], [0., .5, 0., .5, 0.], [.01, .01, .96, .01, .01]])
def test_insufficient_mass_or_buckets_is_explicitly_inconclusive(weights):
    result = scenario_mixture(pd.Series([-.2, -.1, 0., .1, .2]), pd.Series(weights))
    assert result["scenarios"] == []
    assert result["status"].startswith("INCONCLUSIVE_")


def test_zero_weight_extremes_do_not_change_supported_scenarios():
    returns = pd.Series([-.1, 0., .2], index=[1, 2, 3])
    weights = pd.Series([1., 1., 1.], index=returns.index)
    baseline = scenario_mixture(returns, weights)
    extended = pd.concat([pd.Series([-1.], index=[0]), returns, pd.Series([100.], index=[4])])
    assert scenario_mixture(extended, weights) == baseline
    assert baseline["status"] == "MODELED_CONDITIONAL_SCENARIOS_ONLY"
    assert [s["label"] for s in baseline["scenarios"]] == ["bear", "base", "bull"]
    assert [s["mean_return"] for s in baseline["scenarios"]] == [-.1, 0., .2]
    assert sum(s["probability"] for s in baseline["scenarios"]) == pytest.approx(1., abs=.002)


def test_missing_forward_labels_cannot_create_conditional_support():
    result = scenario_mixture(pd.Series([np.nan, .01]), pd.Series([1., 0.]))
    assert result == {"scenarios": [], "status": "INCONCLUSIVE_NO_POSITIVE_CONDITIONAL_SUPPORT"}


@pytest.mark.parametrize("bad", [-1., np.nan, np.inf, True, "1"])
def test_invalid_weights_not_silently_ignored(bad):
    with pytest.raises(ValueError, match="scenario weights"):
        scenario_mixture(pd.Series([-.1, 0., .1]), pd.Series([1., bad, 1.]))


def test_well_supported_weighted_scenarios_preserve_source():
    returns = pd.Series(np.linspace(-.1, .1, 100))
    weights = pd.Series(1., index=returns.index)
    before_returns, before_weights = returns.copy(), weights.copy()
    result = scenario_mixture(returns, weights)
    assert len(result["scenarios"]) == 3
    assert all(s["probability"] > 0 for s in result["scenarios"])
    assert sum(s["probability"] for s in result["scenarios"]) == pytest.approx(1., abs=.002)
    pd.testing.assert_series_equal(returns, before_returns)
    pd.testing.assert_series_equal(weights, before_weights)
