"""#139: future-only regime states never contaminate earlier win/loss OOS."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.winloss import (
    build_pools,
    forward_regime_probs,
    simulate_asset_returns,
    transition_matrix,
)


def _prices(n=140):
    idx = pd.bdate_range("2025-01-02", periods=n, tz="UTC")
    changes = np.array([0.002 if j % 3 else -0.001 for j in range(n)])
    values = 100 * np.exp(np.cumsum(changes))
    close = pd.DataFrame({"ETF": values, "SAFE": 100 + np.arange(n)*.01},
                         index=idx)
    labels = pd.Series(["growth" if j % 5 else "stagnant"
                        for j in range(n)], index=idx)
    return close, labels


def _same_pools(lhs, rhs):
    assert lhs.states == rhs.states
    assert lhs.assets == rhs.assets
    assert lhs.horizon == rhs.horizon
    np.testing.assert_array_equal(lhs.unconditional, rhs.unconditional)
    assert lhs.n_eff == rhs.n_eff
    for regime in lhs.states:
        np.testing.assert_array_equal(lhs.by_state[regime], rhs.by_state[regime])


def test_future_only_crisis_label_and_prices_do_not_change_earlier_forecast():
    close, labels = _prices()
    asof = close.index[85]
    past_close = close.loc[:asof].copy()
    past_labels = labels.loc[:asof].copy()
    unchanged = build_pools(close, labels, asof, horizon=21)
    truncated = build_pools(past_close, past_labels, asof, horizon=21)
    _same_pools(unchanged, truncated)

    poisoned = labels.copy()
    poisoned.iloc[90:] = "unknown_future_crisis"
    poisoned_close = close.copy()
    poisoned_close.iloc[90:, 0] *= 0.01
    poisoned_close.iloc[90:, 1] *= 4
    historical = build_pools(poisoned_close, poisoned, asof, horizon=21)
    _same_pools(historical, truncated)
    assert "unknown_future_crisis" not in historical.states

    # A forecasting path must derive its transition state space from the
    # source snapshot actually available at asof, not global future labels.
    past_transition = transition_matrix(past_labels, truncated.states)
    future_transition = transition_matrix(
        poisoned.loc[:asof], historical.states)
    pd.testing.assert_frame_equal(past_transition, future_transition)
    current = str(past_labels.iloc[-1])
    p_past = forward_regime_probs(current, past_transition, horizon=21)
    p_future = forward_regime_probs(current, future_transition, horizon=21)
    pd.testing.assert_series_equal(p_past, p_future)
    np.testing.assert_array_equal(
        simulate_asset_returns(truncated, p_past, n_sim=500, seed=219),
        simulate_asset_returns(historical, p_future, n_sim=500, seed=219),
    )


def test_newly_observed_state_with_no_matured_outcomes_uses_unconditional():
    close, labels = _prices()
    asof = close.index[85]
    changed = labels.copy()
    changed.iloc[83:86] = "new_state"
    pools = build_pools(close, changed, asof, horizon=21)
    assert "new_state" in pools.states
    assert pools.by_state["new_state"].shape == (0, len(pools.assets))
    assert pools.n_eff["new_state"] == 0.0
    assert pools.shrink_weight("new_state") == 0.0
    p = pd.Series({s: float(s == "new_state") for s in pools.states})
    draws = simulate_asset_returns(pools, p, n_sim=200, seed=71)
    assert draws.shape == (200, 2)
    assert np.isfinite(draws).all()
    assert all(np.any(np.all(pools.unconditional == x, axis=1))
               for x in draws)


def test_future_only_states_cannot_satisfy_missing_asof_labels():
    close, labels = _prices()
    asof = close.index[85]
    historical_labels_absent = labels.iloc[90:].copy()
    with pytest.raises(ValueError, match="no regime labels observable"):
        build_pools(close, historical_labels_absent, asof, horizon=21)
