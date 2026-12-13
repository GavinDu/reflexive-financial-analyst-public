"""#231 — exact HiGHS CVaR LP sale constraints must not tax purchases."""

from copy import deepcopy

import numpy as np
import pytest

from reflexive.research.allocator import cvar_allocate


def _lp(mu, prior, sell_cost, *, sell_allowed=None):
    # Zero-return source panel isolates optimizer cash, constraints and costs.
    # This is a synthetic LP proof, not an empirical out-of-sample forecast.
    returns = np.zeros((40, 2), dtype=float)
    return cvar_allocate(
        returns,
        np.array(mu, dtype=float),
        np.array(prior, dtype=float),
        np.zeros(2, dtype=float),
        es_budget=0.1,
        w_max=np.ones(2),
        alpha=0.95,
        sell_cost=np.array(sell_cost, dtype=float),
        sell_allowed=sell_allowed,
    )


def test_buying_risky_from_cash_is_not_a_taxable_sell():
    out = _lp([0.1, 0.0], [0.2, 0.8], [0.3, 0.0])
    assert out is not None
    assert out["w"] == pytest.approx([1.0, 0.0])
    assert out["tax_cost"] == pytest.approx(0.0)
    assert out["turnover"] == pytest.approx(1.6)
    assert out["net_exp_ret"] == pytest.approx(out["expected_return"])


def test_actual_sell_of_risky_asset_has_positive_tax_and_adjusts_net_return():
    out = _lp([0.0, 0.8], [0.8, 0.2], [0.2, 0.0])
    assert out is not None
    assert out["w"] == pytest.approx([0.0, 1.0])
    assert out["tax_cost"] == pytest.approx(0.16)
    assert out["net_exp_ret"] == pytest.approx(0.8 - 0.16)


def test_forbidden_risky_sale_does_not_ban_buys():
    x = _lp([0.0, 0.8], [0.8, 0.2], [0.2, 0.0], sell_allowed=np.array([False, True]))
    assert x is not None
    assert x["w"] == pytest.approx([0.8, 0.2])
    assert x["tax_cost"] == pytest.approx(0)
    buy = _lp([0.8, 0.0], [0.2, 0.8], [0.2, 0.0], sell_allowed=np.array([False, True]))
    assert buy is not None
    assert buy["w"] == pytest.approx([1.0, 0.0])
    assert buy["tax_cost"] == pytest.approx(0.0)


def test_higher_sell_penalty_does_not_make_sell_tax_disappear():
    prior = [0.8, 0.2]
    cheap = _lp([0.0, 0.7], prior, [0.1, 0.0])
    costly = _lp([0.0, 0.7], prior, [0.5, 0.0])
    assert cheap["tax_cost"] == pytest.approx(0.08)
    assert costly["tax_cost"] == pytest.approx(0.4)
    assert costly["net_exp_ret"] < cheap["net_exp_ret"]


def test_synthetic_inputs_are_immutable():
    prior = [0.8, 0.2]
    before = deepcopy(prior)
    _lp([0.0, 0.7], prior, [0.2, 0.0])
    assert prior == before
