"""RFA forecast must call canonical win/loss research without leaked states."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from reflexive.research.winloss import build_pools
from rfa.forecast import apply


def _files(tmp_path):
    dates = pd.bdate_range("2023-01-01", periods=300)
    rng = np.random.default_rng(9)
    close = pd.DataFrame({
        "SPY": 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.008, 300))),
        "GLD": 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.005, 300))),
    }, index=dates)
    labels = pd.DataFrame({"regime": ["growth" if i % 60 < 30
                                     else "stress" for i in range(300)]},
                          index=dates)
    p = tmp_path / "prices.csv"
    r = tmp_path / "regimes.csv"
    w = tmp_path / "weights.json"
    close.to_csv(p)
    labels.to_csv(r)
    w.write_text(json.dumps({"SPY": 0.6, "GLD": 0.4}))
    return p, r, w, close, labels


def test_forecast_is_research_only_and_has_joint_reward_loss(tmp_path):
    p, r, w, _close, _labels = _files(tmp_path)
    result = apply({"schema": "rfa/1"}, prices=p, regimes=r,
                   weights=w, horizon=21, n_sim=500, seed=4)["forecast"]
    assert result["status"] == "research_only"
    assert result["broker_execution_allowed"] is False
    assert not result["promotion_authorized"]
    assert sum(result["regime_probabilities"].values()) == pytest.approx(1.0)
    assert "reward_to_loss" in result["metrics"]
    assert result["data_provenance_verified"] is False
    assert result["n_historical_windows"] > 100


def test_future_regime_labels_are_not_leaked_into_pool_states(tmp_path):
    _, _, _, close, labels = _files(tmp_path)
    cutoff = close.index[200]
    labels.loc[close.index[250]:, "regime"] = "future_only"
    pools = build_pools(close, labels["regime"], cutoff, horizon=21)
    assert "future_only" not in pools.states
    assert set(pools.states) == {"growth", "stress"}


def test_forecast_refuses_file_containing_future_labels(tmp_path):
    p, r, w, close, _labels = _files(tmp_path)
    with pytest.raises(ValueError, match="after decision asof"):
        apply({"schema": "rfa/1", "asof": close.index[250].isoformat()},
              prices=p, regimes=r, weights=w)
