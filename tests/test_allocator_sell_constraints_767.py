"""SciPy-backed allocation invariants; synthetic returns only."""
import numpy as np
import pytest

from reflexive.research.allocator import cvar_allocate


def _allocate(**overrides):
    args = {"R": np.zeros((4, 2)), "mu": [0.1, 0.0],
            "w_prev": [0.5, 0.5], "cost": [0.0, 0.0],
            "es_budget": 0.1, "w_max": [1.0, 1.0]}
    args.update(overrides)
    return cvar_allocate(**args)


def test_blocked_sale_prevents_reducing_existing_holding():
    result = _allocate(sell_allowed=[True, False])
    assert result is not None
    assert result["w"] == pytest.approx([0.5, 0.5])


def test_blocked_sale_does_not_block_purchase():
    result = _allocate(sell_allowed=[False, True])
    assert result is not None
    assert result["w"] == pytest.approx([1.0, 0.0])


def test_tax_is_charged_to_reduction_not_purchase():
    result = _allocate(sell_cost=[0.9, 0.02])
    assert result is not None
    assert result["w"] == pytest.approx([1.0, 0.0])
    assert result["tax_cost"] == pytest.approx(0.01)
    assert result["net_exp_ret"] == pytest.approx(0.09)


def test_sell_block_and_cap_conflict_is_infeasible():
    assert _allocate(sell_allowed=[True, False], w_max=[1.0, 0.3]) is None


@pytest.mark.parametrize("changes", [
    {"R": np.zeros((0, 2))},
    {"R": [[float("nan"), 0.0]]},
    {"R": [[True, False]]},
    {"alpha": 1.0},
    {"alpha": 0.0},
    {"es_budget": -0.1},
    {"turnover_cap": float("inf")},
    {"mu": [0.1]},
    {"cost": [-0.1, 0.0]},
    {"w_prev": [0.2, 0.2]},
    {"w_max": [1.1, 1.0]},
    {"sell_cost": [-0.1, 0.0]},
    {"sell_allowed": [1, 0]},
])
def test_invalid_solver_inputs_fail_before_scipy(changes):
    # Main refuses each with its own specific message.
    with pytest.raises(ValueError):
        _allocate(**changes)
