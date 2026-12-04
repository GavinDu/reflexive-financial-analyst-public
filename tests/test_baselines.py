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
