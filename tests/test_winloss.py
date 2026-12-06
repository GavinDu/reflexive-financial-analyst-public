"""Tests for the probability-based win/lose layer."""

import numpy as np
import pandas as pd
import pytest

from reflexive.research.winloss import (
    build_pools,
    decision_gate,
    forward_regime_probs,
    portfolio_returns_from,
    regime_contributions,
    simulate_asset_returns,
    tail_sensitivity,
    transition_matrix,
    walk_forward_winloss,
    winloss_metrics,
)


def _panel(n=1800, seed=0, signal=True):
    """Two assets, blocky regimes. signal=True: regime drives returns."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-02", periods=n)
    names = np.array(["calm", "stress", "boom"])
    lab, _i = [], 0
    while len(lab) < n:
        s = rng.choice(3, p=[0.5, 0.2, 0.3])
        lab += [s] * int(rng.integers(40, 120))
    lab = np.array(lab[:n])
    mu = (
        {0: 0.0002, 1: -0.0030, 2: 0.0010}
        if signal
        else {0: 0.0003, 1: 0.0003, 2: 0.0003}
    )
    sd = {0: 0.006, 1: 0.016, 2: 0.007}
    r = np.stack(
        [
            np.array([mu[k] + sd[k] * rng.standard_normal() for k in lab]),
            np.array([0.0002 + 0.006 * rng.standard_normal() for _ in lab]),
        ],
        axis=1,
    )
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=["RISK", "SAFE"]
    )
    return close, pd.Series(names[lab], index=idx)


def test_transition_rows_sum_to_one_and_forward_probs_valid():
    _close, lab = _panel()
    A = transition_matrix(lab)
    assert np.allclose(A.sum(axis=1), 1.0)
    p = forward_regime_probs("calm", A, 21)
    assert abs(p.sum() - 1) < 1e-9 and (p >= 0).all()
    p0 = forward_regime_probs("calm", A, 0)
    assert p0["calm"] == 1.0
    # propagating spreads probability mass away from the certain start
    assert p["calm"] < 1.0


def test_pools_have_no_lookahead():
    close, lab = _panel()
    t = close.index[1000]
    full = build_pools(close, lab, t, horizon=21)
    trunc = build_pools(close.loc[:t], lab.loc[:t], t, horizon=21)
    assert np.allclose(full.unconditional, trunc.unconditional)
    for s in full.states:
        assert np.allclose(full.by_state[s], trunc.by_state[s])
    # last admitted window must have fully elapsed by t
    assert full.stats["n_windows"] == len(close.loc[:t]) - 21


def test_spec_worked_example_reward_to_loss():
    # the research-spec example: 30/25/20/15/10 % over +5,+3,-2,-4,-12 (%)
    rp = np.repeat([0.05, 0.03, -0.02, -0.04, -0.12], [300, 250, 200, 150, 100])
    m = winloss_metrics(rp)
    assert m["gain_G"] == pytest.approx(0.0225, abs=1e-9)
    assert m["loss_L"] == pytest.approx(0.022, abs=1e-9)
    assert m["reward_to_loss"] == pytest.approx(2.25 / 2.2, abs=1e-6)
    # NB: the research spec text says 0.65%, but the arithmetic is
    # 1.5 + 0.75 - 0.4 - 0.6 - 1.2 = 0.05% (= G - L). The spec's own
    # interactive calculator also shows 0.05%.
    assert m["expected_return"] == pytest.approx(0.0005, abs=1e-9)


def test_no_loss_gives_nan_not_infinity():
    m = winloss_metrics(np.full(1000, 0.01))
    assert np.isnan(m["reward_to_loss"]) and m["reward_to_loss_note"]


def test_weights_must_sum_to_one():
    with pytest.raises(ValueError):
        portfolio_returns_from(np.zeros((3, 2)), ["A", "B"], {"A": 0.5, "B": 0.4})


def test_tail_probability_hurts_reward_to_loss():
    close, lab = _panel()
    t = close.index[1500]
    pools = build_pools(close, lab, t)
    base = pd.Series({"calm": 0.5, "stress": 0.1, "boom": 0.4})
    w = {"RISK": 0.6, "SAFE": 0.2, "CASH": 0.2}
    df = tail_sensitivity(pools, base, w, "stress", grid=(0.0, 0.2, 0.5), n_sim=20000)
    assert df["reward_to_loss"].is_monotonic_decreasing
    assert df["es95"].iloc[-1] < df["es95"].iloc[0]


def test_stress_overlay_deepens_tail():
    close, lab = _panel()
    pools = build_pools(close, lab, close.index[1500])
    p = pd.Series({"calm": 0.5, "stress": 0.1, "boom": 0.4})
    w = {"RISK": 0.7, "SAFE": 0.3}
    plain = winloss_metrics(
        portfolio_returns_from(
            simulate_asset_returns(pools, p, 20000, 1), pools.assets, w
        )
    )
    shocked = winloss_metrics(
        portfolio_returns_from(
            simulate_asset_returns(
                pools,
                p,
                20000,
                1,
                stress=[
                    {
                        "name": "funding shock",
                        "prob": 0.05,
                        "returns": {"RISK": -0.25, "SAFE": -0.10},
                    }
                ],
            ),
            pools.assets,
            w,
        )
    )
    assert shocked["es95"] < plain["es95"]
    assert shocked["reward_to_loss"] < plain["reward_to_loss"]


def test_regime_contributions_sum_to_totals():
    close, lab = _panel()
    pools = build_pools(close, lab, close.index[1500])
    p = pd.Series({"calm": 0.5, "stress": 0.1, "boom": 0.4})
    w = {"RISK": 0.6, "SAFE": 0.4}
    df = regime_contributions(pools, p, w)
    assert df["prob"].sum() == pytest.approx(1.0)
    assert df["share_of_expected_loss"].sum() == pytest.approx(1.0)


def test_decision_gate_rules():
    """Gate rule (2026-10-23 rewrite, review N3): act on NET expected
    return gain + ES budget + fresh data. G/L is display only -- a pure
    de-risking (higher G/L, lower return) must NOT pass, and a NaN G/L
    alone must not block."""
    probs_mixed = pd.Series({"a": 0.3, "b": 0.3, "c": 0.4})
    cur = {"reward_to_loss": 1.0, "es95": -0.05, "expected_return": 0.004}
    better = {"reward_to_loss": 1.5, "es95": -0.05, "expected_return": 0.006}
    derisk = {
        "reward_to_loss": 6.4,
        "es95": -0.01,
        "expected_return": 0.0033,
    }  # G/L way up, return down: hold
    risky = {"reward_to_loss": 2.0, "es95": -0.20, "expected_return": 0.009}
    assert decision_gate(probs_mixed, cur, better)["act"] is True
    assert decision_gate(probs_mixed, cur, better)["mixed_regime"] is True
    assert decision_gate(probs_mixed, cur, derisk)["act"] is False
    assert decision_gate(probs_mixed, cur, risky)["act"] is False
    assert decision_gate(probs_mixed, cur, better, data_ok=False)["act"] is False
    nan_gl = {"reward_to_loss": float("nan"), "es95": -0.01, "expected_return": 0.006}
    assert decision_gate(probs_mixed, cur, nan_gl)["act"] is True
    no_ret = {"reward_to_loss": 1.5, "es95": -0.05}
    assert decision_gate(probs_mixed, cur, no_ret)["act"] is False


def test_walk_forward_detects_planted_regime_signal():
    close, lab = _panel(n=2600, seed=1, signal=True)
    res = walk_forward_winloss(
        close, lab, {"RISK": 0.6, "SAFE": 0.4}, min_train=756, n_sim=1500
    )
    s = res["summary"]
    assert s["n_folds"] >= 20
    assert s["crps_improvement"] > 0  # regime info helps on average
    assert 0.0 <= s["var5_breach_rate"] <= 0.25


def test_walk_forward_does_not_claim_win_on_noise():
    close, lab = _panel(n=2600, seed=2, signal=False)
    res = walk_forward_winloss(
        close, lab, {"RISK": 0.6, "SAFE": 0.4}, min_train=756, n_sim=1500
    )
    # labels carry no information about returns: must not be called better
    assert res["summary"]["verdict"] != "REGIME MIXTURE BETTER"


def test_walk_forward_requires_enough_folds_for_verdict():
    close, lab = _panel(n=1000, seed=3)
    res = walk_forward_winloss(close, lab, {"RISK": 1.0}, min_train=756, n_sim=500)
    assert res["summary"]["verdict"].startswith("INCONCLUSIVE")
