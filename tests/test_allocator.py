"""Tests for the research CVaR allocator (reflexive/research/allocator.py).

Scenarios are the review's ILLUSTRATIVE fat-tailed draws (assumed params,
not market estimates); the tests pin the LP's behavior: budget respected,
caps respected, the no-trade band holding BTC when its cost exceeds the
benefit, and estimation-error sensitivity to raw vs shrunk means.
"""

import numpy as np
import pytest

from reflexive.research.allocator import cvar_allocate


@pytest.fixture()
def scenarios():
    rng = np.random.default_rng(7)
    S = 3000
    g = rng.standard_t(5, S) * 0.032 + 0.004  # gold
    b = rng.standard_t(3, S) * 0.12 + 0.01  # btc
    # A long-only position cannot lose more than 100%: the allocator rejects
    # such draws, so floor the fat t(3) tail at -95%.
    b = np.maximum(b, -0.95)
    c = np.full(S, 0.0033)  # cash
    return np.column_stack([g, b, c])


W0 = np.array([0.415, 0.067, 0.518])  # the actual book
COST = np.array([0.0005, 0.0100, 0.0])  # BTC costs 20x gold
WMAX = [0.6, 0.15, 1.0]


def test_budget_and_caps_respected(scenarios):
    mu = np.array([0.0033, 0.0033, 0.0033])
    out = cvar_allocate(scenarios, mu, W0, COST, 0.04, WMAX)
    assert out is not None
    assert out["cvar"] <= 0.04 + 1e-6
    assert np.all(out["w"] <= np.array(WMAX) + 1e-9)
    assert out["w"].sum() == pytest.approx(1.0)


def test_tighter_budget_derisks(scenarios):
    mu = np.array([0.0033, 0.0033, 0.0033])
    loose = cvar_allocate(scenarios, mu, W0, COST, 0.04, WMAX)
    tight = cvar_allocate(scenarios, mu, W0, COST, 0.03, WMAX)
    assert tight["w"][2] > loose["w"][2]  # more cash under a tighter budget


def test_no_trade_band_holds_btc(scenarios):
    # with shrunk mu (no tilt) and a 1% BTC cost, the allocator leaves the
    # BTC weight untouched rather than paying the spread for nothing
    mu = np.array([0.0033, 0.0033, 0.0033])
    out = cvar_allocate(scenarios, mu, W0, COST, 0.04, WMAX)
    assert out["w"][1] == pytest.approx(W0[1], abs=1e-3)


def test_raw_means_flip_the_answer(scenarios):
    # estimation-error sensitivity: raw scenario means dump gold almost
    # entirely -- why mu must be shrunk before an optimizer sees it
    mu = scenarios.mean(0)
    out = cvar_allocate(scenarios, mu, W0, COST, 0.04, WMAX)
    assert out["w"][0] < 0.05
