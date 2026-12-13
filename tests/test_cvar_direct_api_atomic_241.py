"""#241: direct CVaR LP callers must not bypass typed source/risk limits."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from reflexive.research import allocator
from reflexive.research.allocator import cvar_allocate
from rfa.allocate import apply


def _args():
    return {
        "R": np.tile([[-0.01, 0.0], [0.02, 0.0]], (20, 1)),
        "mu": np.array([0.1, 0.0]),
        "w_prev": np.array([0.25, 0.75]),
        "cost": np.array([0.001, 0.0]),
        "es_budget": 0.1,
        "w_max": np.array([1.0, 1.0]),
        "alpha": 0.95,
        "sell_cost": np.array([0.2, 0.0]),
        "sell_allowed": np.array([True, True]),
    }


def test_valid_real_highs_direct_allocation_preserves_self_funding_and_cost_math():
    args = _args()
    snapshot = deepcopy(args)
    out = cvar_allocate(**args)
    assert out is not None
    assert out["w"] == pytest.approx([1.0, 0.0])
    assert out["tax_cost"] == 0
    assert out["net_exp_ret"] == pytest.approx(
        out["expected_return"] - out["trading_cost"] - out["tax_cost"]
    )
    assert sum(out["w"]) == pytest.approx(1.0)
    assert all(
        np.array_equal(args[k], snapshot[k])
        for k in ("R", "mu", "w_prev", "cost", "w_max", "sell_cost", "sell_allowed")
    )
    assert "broker_execution_allowed" not in out


@pytest.mark.parametrize(
    "R",
    [
        1.0,
        np.array([0.1, 0.0]),
        [],
        [[0.1], [0.2, 0.3]],
        [[True, 0.0]],
        [["0.1", 0.0]],
        np.array([[True, False]]),
        np.array([["0.1", "0.0"]]),
        np.array([[0.1, float("nan")]]),
        np.array([[0.1, float("inf")]]),
        [[10**1000, 0.0]],
        [[-1.01, 0.0]],
        np.empty((0, 2)),
        np.empty((2, 0)),
        np.zeros((10001, 2)),
        np.zeros((501, 501)),
    ],
)
def test_invalid_scenario_geometry_and_types_refused_before_solver(R):
    args = _args()
    args["R"] = R
    with pytest.raises(ValueError):
        cvar_allocate(**args)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("mu", ["0.1", 0.0]),
        ("mu", [True, 0.0]),
        ("mu", [0.1]),
        ("mu", [float("inf"), 0.0]),
        ("mu", [10**1000, 0.0]),
        ("w_prev", [0.1, 0.1]),
        ("w_prev", [-0.1, 1.1]),
        ("w_prev", [True, 0.0]),
        ("w_prev", [0.25]),
        ("cost", [0.0]),
        ("cost", ["0", 0]),
        ("cost", [-0.1, 0.0]),
        ("cost", [1.1, 0.0]),
        ("cost", [float("nan"), 0.0]),
        ("w_max", [False, 1.0]),
        ("w_max", [0.4, 0.4]),
        ("w_max", [1.01, 1.0]),
        ("sell_cost", [0.2]),
        ("sell_cost", [False, 0.0]),
        ("sell_cost", [-0.1, 0.0]),
        ("sell_cost", [1.1, 0.0]),
        ("sell_cost", [float("nan"), 0.0]),
        ("sell_allowed", [1, 0]),
        ("sell_allowed", [True]),
        ("sell_allowed", np.array([1, 0])),
    ],
)
def test_invalid_direct_vectors_rejected(field, bad):
    args = _args()
    args[field] = bad
    with pytest.raises(ValueError):
        cvar_allocate(**args)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("es_budget", True),
        ("es_budget", "0.1"),
        ("es_budget", float("nan")),
        ("es_budget", -0.1),
        ("es_budget", 1.1),
        ("es_budget", 10**1000),
        ("alpha", False),
        ("alpha", 0),
        ("alpha", 1),
        ("alpha", "0.95"),
        ("alpha", float("inf")),
        ("turnover_cap", "0.2"),
        ("turnover_cap", True),
        ("turnover_cap", -0.01),
        ("turnover_cap", 2.01),
        ("turnover_cap", float("nan")),
    ],
)
def test_invalid_direct_risk_policy_rejected(field, bad):
    args = _args()
    args[field] = bad
    with pytest.raises(ValueError):
        cvar_allocate(**args)


def test_disabled_selling_forbids_actual_sale_but_still_allows_buy():
    args = _args()
    args["sell_allowed"] = np.array([False, True])
    out = cvar_allocate(**args)
    assert out["w"][0] >= 0.25
    assert out["tax_cost"] == 0


def test_optional_sell_cost_is_zero_research_hypothesis_only():
    args = _args()
    args["sell_cost"] = None
    out = cvar_allocate(**args)
    assert out is not None
    assert out["tax_cost"] == 0
    assert "broker_execution_allowed" not in out


def test_invalid_solver_solution_cannot_become_candidate(monkeypatch):
    args = _args()
    nv = 3 * 2 + 1 + 40
    monkeypatch.setattr(
        allocator,
        "linprog",
        lambda *a, **kw: SimpleNamespace(success=True, x=np.zeros(nv)),
    )
    assert cvar_allocate(**args) is None
    monkeypatch.setattr(
        allocator,
        "linprog",
        lambda *a, **kw: SimpleNamespace(success=True, x=np.full(nv, float("nan"))),
    )
    assert cvar_allocate(**args) is None


def test_invalid_direct_solver_evidence_never_creates_broker_permission():
    out = cvar_allocate(**_args())
    assert "broker_execution_allowed" not in out


def test_direct_long_unbounded_scenario_row_rejected_preallocation():
    args = _args()
    args["R"] = [[0.0] * 1001]
    with pytest.raises(ValueError, match="dense|bounded"):
        cvar_allocate(**args)


def test_document_adapter_core_unfunded_max_weights_fails_closed_not_crash():
    doc = {
        "book": {
            "positions": [
                {"ticker": "SPY", "weight": 0.25},
                {"ticker": "CASH", "weight": 0.75},
            ]
        },
        "strategic": {"assets": ["SPY", "CASH"]},
        "scenarios": {
            "assets": ["SPY", "CASH"],
            "returns": [[-0.01, 0.0], [0.02, 0.0]] * 20,
        },
        "policy": {
            "allocation": {
                "es_budget": 0.1,
                "alpha": 0.95,
                "mu": [0.1, 0.0],
                "cost": [0.001, 0.0],
                "w_max": [0.3, 0.3],
            }
        },
        "tax_costs": {"asset_rates": {"SPY": 0.2, "CASH": 0.0, "default": 0.4}},
    }
    result = apply(doc)["proposal"]
    assert result == {
        "status": "not_ready",
        "reason_code": "invalid_allocator_core_inputs",
    }
    assert "broker_execution_allowed" not in result
