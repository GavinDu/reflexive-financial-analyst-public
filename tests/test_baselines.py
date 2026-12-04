"""Baseline ladder: B0/B1/B2, paired block bootstrap, trial counter."""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.baselines import (ladder_samples,
                                          paired_block_bootstrap,
                                          walk_forward_ladder)
from reflexive.research.registry import Registry


def _vol_clustered(n=2500, seed=11):
    """GARCH-ish returns: two vol regimes switching in blocks -- the
    setting where implied-vol scaling should help."""
    rng = np.random.default_rng(seed)
    vol = np.where((np.arange(n) // 250) % 2 == 0, 0.006, 0.02)
    rets = rng.normal(0, vol)
    px = pd.Series(100 * np.exp(np.cumsum(rets)),
                   index=pd.bdate_range("2015-01-01", periods=n))
    vix = pd.Series(vol * np.sqrt(252) * 100,
                    index=px.index).rolling(21, min_periods=1).mean()
    return px, vix


def test_ladder_samples_shapes():
    px, vix = _vol_clustered()
    s = ladder_samples(px, vix, px.index[1500])
    assert set(s) == {"B0", "B1", "B2"}
    assert all(len(v) > 500 for v in s.values())


def test_block_bootstrap_verdicts():
    same = paired_block_bootstrap(np.zeros(60))
    assert same["verdict"] == "INCONCLUSIVE"
    better = paired_block_bootstrap(np.full(60, 0.001))
    assert better["verdict"] == "BETTER"
    worse = paired_block_bootstrap(np.full(60, -0.001))
    assert worse["verdict"] == "WORSE"
    few = paired_block_bootstrap(np.array([0.01, -0.01]))
    assert "INCONCLUSIVE" in few["verdict"]


def test_vol_scaling_not_worse_under_clustering():
    """On vol-clustered data B1's mean CRPS must not lose to B0 by more
    than noise; the paired verdict itself may be INCONCLUSIVE (power)."""
    px, vix = _vol_clustered()
    out = walk_forward_ladder(px, vix, min_train=756)
    assert len(out["folds"]) > 20
    mc = out["comparison"]["mean_crps"]
    assert mc["B1"] <= mc["B0"] * 1.02


def test_trial_counter(tmp_path):
    r = Registry(tmp_path)
    assert r.trial_count() == 0
    r.register("a", "factor", "tests.test_baselines._vol_clustered")
    r.register("b", "factor", "tests.test_baselines._vol_clustered")
    assert r.trial_count() == 2


def test_bootstrap_does_not_droplast_invalid_folds_to_manufacture_significance():
    for values in (np.array([0.02] * 20 + [np.nan]),
                   np.array([0.02] * 20 + [np.inf])):
        with pytest.raises(ValueError, match="complete finite"):
            paired_block_bootstrap(values)
    for block, n_boot in ((0, 100), (2, 0), (31, 100)):
        with pytest.raises(ValueError, match="paired bootstrap"):
            paired_block_bootstrap(np.ones(30), block=block, n_boot=n_boot)


def test_overlapping_forecast_horizon_not_called_nonoverlapping_oos():
    prices, vix = _vol_clustered(n=1250)
    with pytest.raises(ValueError, match="nonoverlapping"):
        walk_forward_ladder(prices, vix, horizon=21, min_train=756, step=1)


def test_missing_prices_cannot_shorten_forward_outcome_horizon():
    px, vix = _vol_clustered(n=1250)
    corrupted = px.copy()
    corrupted.iloc[500] = float("nan")
    with pytest.raises(ValueError, match="missing historical price sessions"):
        ladder_samples(corrupted, vix, px.index[1100])
    with pytest.raises(ValueError, match="missing historical price sessions"):
        walk_forward_ladder(corrupted, vix, min_train=756)


def test_missing_implied_vol_fold_cannot_be_skipped_to_find_winner():
    px, vix = _vol_clustered(n=1250)
    missing = vix.copy()
    missing.iloc[100] = 0.0
    with pytest.raises(ValueError, match="invalid point-in-time implied volatility"):
        ladder_samples(px, missing, px.index[1100])
    with pytest.raises(ValueError, match="incomplete point-in-time baseline fold"):
        walk_forward_ladder(px, missing, min_train=756)
