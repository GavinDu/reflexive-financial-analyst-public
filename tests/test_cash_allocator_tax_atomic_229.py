"""#229: CVaR allocator and tax evaluator agree on base CASH non-taxability."""

from copy import deepcopy

import numpy as np
import pytest

from rfa.allocate import apply
from rfa.tax import evaluate


def _doc():
    return {
        "book": {
            "total_market_value": 10000.0,
            "positions": [
                {"ticker": "SPY", "weight": 0.2, "market_value": 2000.0},
                {"ticker": "CASH", "weight": 0.8, "market_value": 8000.0},
            ],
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
            "returns": np.tile([0.01, 0.0], (40, 1)).tolist(),
        },
        "tax_costs": {
            "asset_rates": {"SPY": 0.2, "default": 0.4},
            "sell_blocked_tickers": [],
        },
    }


def test_allocator_spends_cash_with_zero_tax_but_no_fake_approval():
    doc = _doc()
    before = deepcopy(doc)
    proposal = apply(doc)["proposal"]
    assert doc == before
    assert proposal["status"] == "candidate"
    assert proposal["weights"] == pytest.approx([1.0, 0.0])
    assert proposal["tax_cost"] == pytest.approx(0.0)
    assert proposal["net_expected_return"] == pytest.approx(0.1)
    assert "broker_execution_allowed" not in proposal


def test_allocator_evaluator_cash_tax_parity_under_same_model():
    doc = _doc()
    result = apply(doc)
    book = result["book"]
    book["positions"] = list(book["positions"])
    result["proposal"]["trading_cost"] = 0.001
    result["tax_costs"]["asset_rates"]["CASH"] = 0.0
    ev = evaluate(result)["tax_costs"]["evaluation"]
    assert ev["estimated_tax"] == 0.0
    assert ev["estimated_trading_cost"] == 10.0
    assert ev["estimated_all_in_cost"] == 10.0


@pytest.mark.parametrize("bad", [0.4, -0.1, True, False, "0", None, float("nan")])
def test_forged_cash_rate_is_not_accepted_as_optimizer_cost(bad):
    doc = _doc()
    doc["tax_costs"]["asset_rates"]["CASH"] = bad
    proposal = apply(doc)["proposal"]
    assert proposal["status"] == "not_ready"
    assert proposal["reason_code"] == "invalid_cash_tax_rate"


def test_explicit_blocked_cash_does_not_invent_cash_sell_lots():
    doc = _doc()
    doc["tax_costs"]["sell_blocked_tickers"] = ["CASH"]
    proposal = apply(doc)["proposal"]
    assert proposal == {"status": "not_ready", "reason_code": "invalid_cash_lot_block"}


def test_risky_security_sale_still_has_cost_when_expected_gain_high():
    doc = _doc()
    doc["book"]["positions"][0]["weight"] = 0.8
    doc["book"]["positions"][0]["market_value"] = 8000.0
    doc["book"]["positions"][1]["weight"] = 0.2
    doc["book"]["positions"][1]["market_value"] = 2000.0
    # Test actual SPY disposal against a different risky asset, not a
    # fictitious +80% expected return on base USD CASH.
    doc["book"]["positions"][1]["ticker"] = "GLD"
    doc["strategic"]["assets"][1] = "GLD"
    doc["scenarios"]["assets"][1] = "GLD"
    doc["tax_costs"]["asset_rates"]["GLD"] = 0.0
    doc["policy"]["allocation"]["mu"] = [0.0, 0.8]
    out = apply(doc)["proposal"]
    assert out["status"] == "candidate"
    assert out["weights"][0] < 0.01
    assert out["tax_cost"] > 0.1
