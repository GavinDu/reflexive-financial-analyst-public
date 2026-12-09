"""#311: the number of neutralized PCA factors must match the fold rank.

This test runs the actual walk-forward scorer while replacing beta estimation
and latent factor extraction with deterministic, inspectable numerical sources.
It does not attest real provider PIT inputs or full native backtesting.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_frozen_walkforward_routing_atomic_290 import _inject, _prices

from reflexive.research.hidden.walkforward import walk_forward_event_score


@pytest.mark.parametrize("basis", ["train_frozen", "retrospective"])
@pytest.mark.parametrize("rank", [1, 2, 3])
def test_exact_requested_rank_used_in_factor_neutral_event_responses(monkeypatch, basis, rank):
    _inject(monkeypatch)
    modules = sys.modules
    factors_mod = modules["reflexive.research.hidden.factors"]
    fold_mod = modules["reflexive.research.hidden.fold_factors"]
    events_mod = modules["reflexive.research.hidden.events"]
    captured = {}

    def scores(returns, k):
        assert k == rank
        # Each LF is observable from the same source rows, with distinct
        # nonzero trajectories so the higher-rank subtraction matters.
        x = np.arange(1, len(returns) + 1, dtype=float)
        return pd.DataFrame({f"LF{i + 1}": (i + 1) * x / len(x)
                             for i in range(k)}, index=returns.index)

    def legacy(returns, n_factors):
        return scores(returns, n_factors), pd.DataFrame(), pd.Series(dtype=float)

    def frozen(returns, *, decision_asof, n_factors, label_horizon_sessions):
        assert decision_asof == returns.index[-1]
        assert label_horizon_sessions == 5
        return SimpleNamespace(scores=scores(returns, n_factors))

    factors_mod.extract_latent_factors = legacy
    fold_mod.fit_frozen_asof_fold = frozen

    def betas(returns, factors):
        assert factors.shape[1] == rank
        captured["return_source"] = returns.copy(deep=True)
        captured["factor_source"] = factors.copy(deep=True)
        return {asset: pd.DataFrame({key: np.full(len(returns), (j + 1) / 10)
                                     for j, key in enumerate(factors.columns)},
                                    index=returns.index)
                for asset in returns.columns}

    def neutralize(returns, betas, factors, *, n_factors):
        # This is the actual scorer's call boundary: the independent n_factors
        # parameter must not silently fall back to the residualizer default=1.
        assert n_factors == rank
        names = list(factors.columns[:n_factors])
        common = sum(betas["GLD"][name] * factors[name] for name in names)
        neutral = returns.copy(deep=True)
        neutral["GLD"] = returns["GLD"] - common
        captured["neutral"] = neutral.copy(deep=True)
        captured["used_columns"] = names
        return neutral

    def consume_events(raw, neutral, factors):
        pd.testing.assert_frame_equal(neutral, captured["neutral"])
        assert list(factors.columns) == captured["used_columns"]
        captured["events_input_seen"] = True
        return []

    factors_mod.estimate_betas = betas
    factors_mod.factor_neutral_returns = neutralize
    events_mod.make_events = consume_events

    close = _prices()
    unchanged = close.copy(deep=True)
    result = walk_forward_event_score(
        close, "GLD", horizon=5, step=63, n_factors=rank,
        min_assets=3, min_events=8, factor_basis=basis,
    )
    assert result.empty
    assert captured["events_input_seen"]
    assert captured["used_columns"] == [f"LF{i + 1}" for i in range(rank)]
    full_return = captured["return_source"]["GLD"]
    full_factor = captured["factor_source"]
    expected = full_return - sum((i + 1) / 10 * full_factor[f"LF{i + 1}"]
                                 for i in range(rank))
    pd.testing.assert_series_equal(captured["neutral"]["GLD"], expected.rename("GLD"))
    if rank >= 2:
        one_factor_only = full_return - .1 * full_factor["LF1"]
        assert not np.allclose(captured["neutral"]["GLD"], one_factor_only)
    pd.testing.assert_frame_equal(close, unchanged)


def test_multi_factor_rank_is_checked_before_model_access(monkeypatch):
    _inject(monkeypatch)
    # Rank greater than available measured assets cannot reach factor models.
    with pytest.raises(ValueError, match="research protocol"):
        walk_forward_event_score(_prices(), "GLD", n_factors=4,
                                 factor_basis="train_frozen")
