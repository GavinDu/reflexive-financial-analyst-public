"""Atomic #245: no fictitious CASH price-return alpha in the allocation LP."""

from copy import deepcopy

import pytest

from rfa.allocate import apply


def _doc():
    return {
        "book": {
            "positions": [
                {"ticker": "SPY", "weight": 0.2},
                {"ticker": "CASH", "weight": 0.8},
            ]
        },
        "policy": {
            "allocation": {
                "es_budget": 0.1,
                "alpha": 0.95,
                "mu": [0.1, 0.0],
                "cost": [0.0, 0.0],
                "w_max": [1.0, 1.0],
            }
        },
        "strategic": {"assets": ["SPY", "CASH"]},
        "scenarios": {
            "assets": ["SPY", "CASH"],
            "returns": [[-0.01, 0.0], [0.02, 0.0]] * 20,
        },
        "tax_costs": {"asset_rates": {"SPY": 0.2, "CASH": 0.0}},
    }


@pytest.mark.parametrize("invalid", [0.01, -0.01, 0.8, -0.8, 1.0, 1e-6, -1e-6])
def test_fabricated_cash_mu_denied(invalid):
    doc = _doc()
    doc["policy"]["allocation"]["mu"][1] = invalid
    before = deepcopy(doc)
    outcome = apply(doc)["proposal"]
    assert doc == before
    assert outcome == {
        "status": "not_ready",
        "reason_code": "invalid_cash_expected_return",
    }
    assert "broker_execution_allowed" not in outcome


@pytest.mark.parametrize("tiny", [0.0, -0.0, 1e-15, -1e-15])
def test_zero_or_ulp_cash_mu_is_valid(tiny):
    doc = _doc()
    doc["policy"]["allocation"]["mu"][1] = tiny
    outcome = apply(doc)["proposal"]
    assert outcome["status"] == "candidate"
    assert outcome["tax_cost"] == pytest.approx(0.0)


def test_no_cash_symbol_does_not_forbid_other_risky_or_currency_alpha():
    doc = _doc()
    doc["book"]["positions"][1]["ticker"] = "EURUSD"
    doc["strategic"]["assets"][1] = "EURUSD"
    doc["scenarios"]["assets"][1] = "EURUSD"
    doc["policy"]["allocation"]["mu"][1] = 0.2
    doc["tax_costs"]["asset_rates"].pop("CASH")
    doc["tax_costs"]["asset_rates"]["EURUSD"] = 0.1
    result = apply(doc)["proposal"]
    assert result["status"] in ("candidate", "infeasible")


def test_explicit_strategic_mu_cannot_override_cash_guard():
    doc = _doc()
    doc["strategic"]["mu"] = [0.1, 0.8]
    assert apply(doc)["proposal"]["reason_code"] == "invalid_cash_expected_return"


def test_actual_risk_asset_mu_remains_valid():
    doc = _doc()
    doc["strategic"]["mu"] = [0.2, 0.0]
    out = apply(doc)["proposal"]
    assert out["status"] == "candidate"
    assert out["expected_return"] > 0
    assert out["net_expected_return"] <= out["expected_return"]
