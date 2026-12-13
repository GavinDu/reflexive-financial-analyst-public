"""#239: hypothetical CASH price return must not manufacture carry or alpha.

This validates price-return domains, not exchange timestamps, FX funding,
interest cash accrual, tradable fills or broker custody.
"""

from copy import deepcopy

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
            "returns": [[-0.01, 0.0], [0.02, 0.0]] * 20,
        },
        "policy": {
            "allocation": {
                "es_budget": 0.1,
                "alpha": 0.95,
                "mu": [0.1, 0.0],
                "cost": [0.001, 0.0],
                "w_max": [1.0, 1.0],
            }
        },
        "tax_costs": {"asset_rates": {"SPY": 0.2, "CASH": 0.0, "default": 0.4}},
    }


def _refused(doc):
    prior = deepcopy(doc)
    result = apply(doc)["proposal"]
    assert doc == prior
    assert result == {"status": "not_ready", "reason_code": "invalid_scenario_returns"}
    assert "broker_execution_allowed" not in result


@pytest.mark.parametrize(
    "cash_return",
    [
        0.000001,
        -0.000001,
        0.10,
        -0.10,
        1.0,
        -1.0,
    ],
)
def test_fake_base_cash_price_appreciation_and_depreciation_denied(cash_return):
    doc = _doc()
    doc["scenarios"]["returns"][0][1] = cash_return
    _refused(doc)


def test_cash_return_rejected_in_later_rows_not_just_first():
    doc = _doc()
    doc["scenarios"]["returns"][-1][1] = 0.0001
    _refused(doc)


@pytest.mark.parametrize("tiny", [0.0, -0.0, 1e-15, -1e-15])
def test_zero_or_roundoff_only_cash_price_change_is_valid(tiny):
    doc = _doc()
    doc["scenarios"]["returns"][0][1] = tiny
    result = apply(doc)["proposal"]
    assert result["status"] == "candidate"
    assert "broker_execution_allowed" not in result


@pytest.mark.parametrize("asset_return", [-1.000001, -1.1, -2.0])
def test_long_only_security_cannot_lose_more_than_100_percent(asset_return):
    doc = _doc()
    doc["scenarios"]["returns"][4][0] = asset_return
    _refused(doc)


def test_exact_total_loss_price_return_valid_but_solver_decides_feasibility():
    doc = _doc()
    doc["scenarios"]["returns"][0][0] = -1.0
    result = apply(doc)["proposal"]
    assert result["status"] in ("candidate", "infeasible")
    assert "broker_execution_allowed" not in result


def test_genuine_more_than_100_percent_gain_not_rejected_by_lower_bound():
    doc = _doc()
    doc["scenarios"]["returns"][0][0] = 2.1
    result = apply(doc)["proposal"]
    assert result["status"] in ("candidate", "infeasible")


def test_foreign_currency_symbol_is_not_model_cash_bucket():
    doc = _doc()
    doc["book"]["positions"][1]["ticker"] = "EURUSD"
    doc["strategic"]["assets"][1] = "EURUSD"
    doc["scenarios"]["assets"][1] = "EURUSD"
    doc["tax_costs"]["asset_rates"] = {"SPY": 0.2, "EURUSD": 0.1}
    doc["scenarios"]["returns"][0][1] = 0.001
    # FX economic and custody modeling remains external; this source rule
    # must not misclassify a non-CASH asset as an impossible model return.
    result = apply(doc)["proposal"]
    assert result["status"] in ("candidate", "infeasible")


def test_challenger_control_preserves_previous_buy_sell_tax_math():
    doc = _doc()
    original = deepcopy(doc)
    result = apply(doc)["proposal"]
    assert doc == original
    assert result["status"] == "candidate"
    assert result["tax_cost"] == pytest.approx(0.0)
    assert result["trading_cost"] > 0.0
    assert result["net_expected_return"] < result["expected_return"]
