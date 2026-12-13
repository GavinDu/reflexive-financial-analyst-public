"""#243: sparse HiGHS CVaR must match the original dense LP mathematics.

This tests synthetic source inputs; it does not prove real PIT, fills or alpha.
"""

import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import linprog

from reflexive.research import allocator
from reflexive.research.allocator import cvar_allocate


def _dense_reference(
    R, mu, prior, fees, sell_tax, alpha, es_budget, turnover_cap=None, sell_allowed=None
):
    """Independent dense reference matrix for differential quant testing."""
    S, N = R.shape
    nv = 3 * N + 1 + S
    c = np.concatenate((-mu, fees, [0.0], np.zeros(S), sell_tax))
    I = np.eye(N)
    z = np.zeros((N, 1 + S + N))
    upper = [
        np.hstack(
            [-R, np.zeros((S, N)), -np.ones((S, 1)), -np.eye(S), np.zeros((S, N))]
        )
    ]
    bound = [np.zeros(S)]
    budget = np.zeros((1, nv))
    budget[0, 2 * N] = 1.0
    budget[0, 2 * N + 1 : 2 * N + 1 + S] = 1.0 / ((1.0 - alpha) * S)
    upper.append(budget)
    bound.append([es_budget])
    upper.extend([np.hstack([I, -I, z]), np.hstack([-I, -I, z])])
    bound.extend([prior, -prior])
    if turnover_cap is not None:
        cap = np.zeros((1, nv))
        cap[0, N : 2 * N] = 1.0
        upper.append(cap)
        bound.append([turnover_cap])
    selling = np.zeros((N, nv))
    selling[:, :N] = -I
    selling[:, 2 * N + 1 + S :] = -I
    upper.append(selling)
    bound.append(-prior)
    equal = np.zeros((1, nv))
    equal[0, :N] = 1.0
    allowed = [True] * N if sell_allowed is None else sell_allowed
    bounds = (
        [(0, 1)] * N
        + [(0, None)] * N
        + [(None, None)]
        + [(0, None)] * S
        + [(0, None) if flag else (0, 0) for flag in allowed]
    )
    return linprog(
        c,
        A_ub=np.vstack(upper),
        b_ub=np.concatenate(bound),
        A_eq=equal,
        b_eq=[1.0],
        bounds=bounds,
        method="highs",
    )


@pytest.mark.parametrize("cap", [None, 0.3, 0.9])
def test_sparse_and_dense_reference_agree_on_objective_and_sell_variables(cap):
    rng = np.random.default_rng(11)
    R = rng.uniform(-0.02, 0.02, (40, 3))
    mu = np.array([0.03, 0.04, 0.0])
    prior = np.array([0.4, 0.4, 0.2])
    fees = np.array([0.002, 0.001, 0.0])
    taxes = np.array([0.03, 0.07, 0.0])
    common = {"es_budget": 0.07, "alpha": 0.9, "turnover_cap": cap}
    optimized = cvar_allocate(
        R,
        mu,
        prior,
        fees,
        0.07,
        np.ones(3),
        alpha=0.9,
        turnover_cap=cap,
        sell_cost=taxes,
    )
    dense = _dense_reference(R, mu, prior, fees, taxes, **common)
    assert dense.success and optimized is not None
    np.testing.assert_allclose(optimized["w"], dense.x[:3], atol=1e-6, rtol=1e-6)
    delta = np.abs(dense.x[:3] - prior)
    assert optimized["turnover"] == pytest.approx(sum(delta), abs=1e-6)
    assert optimized["trading_cost"] == pytest.approx(fees @ delta, abs=1e-6)
    assert optimized["tax_cost"] == pytest.approx(
        taxes @ dense.x[2 * 3 + 1 + 40 :], abs=1e-6
    )
    assert optimized["net_exp_ret"] == pytest.approx(
        mu @ dense.x[:3] - fees @ delta - taxes @ dense.x[2 * 3 + 1 + 40 :], abs=1e-6
    )


def test_real_highs_receives_sparse_constraint_matrices(monkeypatch):
    actual = allocator.linprog
    seen = []

    def witnessed(*args, **kwargs):
        assert sparse.isspmatrix_csr(kwargs["A_ub"])
        assert sparse.isspmatrix_csr(kwargs["A_eq"])
        seen.append((kwargs["A_ub"].shape, kwargs["A_ub"].nnz))
        return actual(*args, **kwargs)

    monkeypatch.setattr(allocator, "linprog", witnessed)
    R = np.tile([[-0.01, 0.0], [0.01, 0.0]], (100, 1))
    result = cvar_allocate(
        R,
        np.array([0.05, 0.0]),
        np.array([0.5, 0.5]),
        np.array([0.001, 0.0]),
        0.2,
        np.ones(2),
    )
    assert result is not None
    assert seen[0][0][0] == 200 + 1 + 4 + 2
    assert seen[0][1] < 12 * 200


@pytest.mark.parametrize("sessions", [2000, 10000])
def test_sparse_core_accepts_multi_thousand_scenarios(sessions):
    R = np.tile([[0.01, 0.0]], (sessions, 1))
    out = cvar_allocate(
        R,
        np.array([0.02, 0.0]),
        np.array([0.25, 0.75]),
        np.array([0.001, 0.0]),
        es_budget=0.1,
        w_max=np.ones(2),
        sell_cost=np.array([0.2, 0.0]),
    )
    assert out is not None
    assert out["w"] == pytest.approx([1.0, 0.0])
    assert out["net_exp_ret"] == pytest.approx(
        out["expected_return"] - out["trading_cost"] - out["tax_cost"]
    )
    assert "broker_execution_allowed" not in out


def test_blocked_security_sale_equivalent_under_dense_and_sparse():
    rng = np.random.default_rng(15)
    R = rng.uniform(-0.02, 0.02, (40, 2))
    mu = np.array([0.0, 0.08])
    prior = np.array([0.8, 0.2])
    fees = np.array([0.001, 0.001])
    sell_tax = np.array([0.05, 0.0])
    allowed = np.array([False, True])
    sparse_out = cvar_allocate(
        R,
        mu,
        prior,
        fees,
        0.2,
        np.ones(2),
        alpha=0.9,
        sell_cost=sell_tax,
        sell_allowed=allowed,
    )
    dense = _dense_reference(
        R, mu, prior, fees, sell_tax, 0.9, 0.2, sell_allowed=allowed
    )
    assert dense.success and sparse_out is not None
    np.testing.assert_allclose(sparse_out["w"], dense.x[:2], atol=1e-6)
    assert sparse_out["w"][0] >= 0.8 - 1e-7
    assert sparse_out["tax_cost"] == pytest.approx(0.0)
