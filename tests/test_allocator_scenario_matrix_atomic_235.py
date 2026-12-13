"""#235: CVaR input panel requires exact 2-D typed observed asset labels.

Synthetic zero/small returns are only input-contract examples, not PIT or
out-of-sample evidence or capital authorization.
"""

from copy import deepcopy

import numpy as np
import pytest

from rfa.allocate import apply


def _doc():
    return {
        "book": {
            "positions": [
                {"ticker": "SPY", "weight": 0.25},
                {"ticker": "CASH", "weight": 0.75},
            ]
        },
        "strategic": {"assets": ["SPY", "CASH"]},
        "scenarios": {
            "assets": ["SPY", "CASH"],
            "returns": [[0.01, 0.0], [-0.03, 0.0]] * 20,
        },
        "policy": {
            "allocation": {
                "es_budget": 0.10,
                "alpha": 0.95,
                "mu": [0.10, 0.0],
                "cost": [0.0, 0.0],
                "w_max": [1.0, 1.0],
            }
        },
        "tax_costs": {"asset_rates": {"SPY": 0.20, "default": 0.40}},
    }


def _reason(doc):
    before = deepcopy(doc)
    result = apply(doc)
    assert result is not doc
    # A failed read must not rewrite caller's original data.
    assert doc == before
    assert result["proposal"]["status"] == "not_ready"
    assert "broker_execution_allowed" not in result["proposal"]
    return result["proposal"]["reason_code"]


def test_valid_ordered_typed_panel_still_uses_real_highs_and_is_research_only():
    doc = _doc()
    snapshot = deepcopy(doc)
    proposal = apply(doc)["proposal"]
    assert doc == snapshot
    assert proposal["status"] == "candidate"
    assert proposal["weights"] == pytest.approx([1.0, 0.0])
    assert proposal["tax_cost"] == pytest.approx(0.0)
    assert "broker_execution_allowed" not in proposal


@pytest.mark.parametrize(
    "labels",
    [
        ["CASH", "SPY"],
        ["SPY", "GLD"],
        ["SPY", "SPY"],
        ["SPY"],
        [],
        None,
        ("SPY", "CASH"),
        "SPY,CASH",
    ],
)
def test_wrong_missing_duplicate_or_reordered_source_columns_refused(labels):
    doc = _doc()
    doc["scenarios"]["assets"] = labels
    assert _reason(doc) == "scenario_asset_mismatch"


def test_strategic_assets_missing_uses_still_explicit_source_labels():
    doc = _doc()
    del doc["strategic"]["assets"]
    assert apply(doc)["proposal"]["status"] == "candidate"


@pytest.mark.parametrize(
    "returns",
    [
        [],
        {},
        None,
        1.0,
        "0.1",
        [[0.01]],
        [[0.01, 0.0, 0.1]],
        [(0.01, 0.0)],
        [[True, 0.0]],
        [[False, 0.0]],
        [["0.01", 0.0]],
        [[0.01, "0"]],
        [[None, 0.0]],
        [[float("nan"), 0.0]],
        [[float("inf"), 0.0]],
        [[-float("inf"), 0.0]],
        [[10**1000, 0.0]],
        [[0.0, 0.0], [1.0]],
    ],
)
def test_poisoned_scenario_observations_fail_closed_not_coerced(returns):
    doc = _doc()
    doc["scenarios"]["returns"] = returns
    if returns is None:
        assert _reason(doc) == "missing_scenarios"
    else:
        assert _reason(doc) == "invalid_scenario_returns"


def test_numpy_array_not_silently_accepted_from_non_json_source():
    doc = _doc()
    doc["scenarios"]["returns"] = np.zeros((40, 2))
    assert apply(doc)["proposal"] == {
        "status": "not_ready",
        "reason_code": "invalid_scenario_returns",
    }


def test_missing_or_nonmapping_scenarios_fail_closed():
    doc = _doc()
    del doc["scenarios"]
    assert _reason(doc) == "missing_scenarios"
    doc["scenarios"] = "fake panel"
    assert _reason(doc) == "invalid_scenario_returns"


def test_row_limit_checked_before_solver_allocation():
    doc = _doc()
    doc["scenarios"]["returns"] = [[0.0, 0.0]] * 10001
    assert _reason(doc) == "invalid_scenario_returns"


def test_matrix_cell_limit_checked_before_solver_allocation():
    doc = _doc()
    names = [f"ASSET{i}" for i in range(1000)]
    doc["strategic"]["assets"] = names
    doc["scenarios"]["assets"] = names
    doc["scenarios"]["returns"] = [[0.0] * 1000] * 251
    assert _reason(doc) == "invalid_scenario_returns"


def test_valid_negative_loss_return_remains_valid_observation():
    doc = _doc()
    doc["scenarios"]["returns"][0][0] = -0.99
    # Source validation should not erase a legitimate severe scenario loss;
    # risk feasibility, as distinct from panel typing, belongs to solver.
    result = apply(doc)["proposal"]
    assert result["status"] in ("candidate", "infeasible")


def test_object_values_inside_asset_labels_cannot_call_numpy_truthiness():
    doc = _doc()
    doc["scenarios"]["assets"] = [np.asarray(["SPY"]), "CASH"]
    result = apply(doc)["proposal"]
    assert result == {"status": "not_ready", "reason_code": "scenario_asset_mismatch"}


@pytest.mark.parametrize("strategic", ["SPY", True, 1, ["SPY"]])
def test_malformed_strategy_container_is_not_trusted(strategic):
    doc = _doc()
    doc["strategic"] = strategic
    assert _reason(doc) == "invalid_asset_inventory"
