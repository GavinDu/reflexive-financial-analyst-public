"""#229: base-currency cash funding cannot generate fictitious gain taxes."""

from copy import deepcopy

import pytest

from rfa.tax import evaluate
from rfa.tax_law_sources import validated_asset_rates


def _candidate():
    return {
        "book": {
            "total_market_value": 10000.0,
            "positions": [
                {"ticker": "SPY", "weight": 0.4, "market_value": 4000.0},
                {"ticker": "GLD", "weight": 0.2, "market_value": 2000.0},
                {"ticker": "CASH", "weight": 0.4, "market_value": 4000.0},
            ],
        },
        "proposal": {
            "status": "candidate",
            "assets": ["SPY", "GLD", "CASH"],
            "weights": [0.6, 0.2, 0.2],
            "trading_cost": 0.001,
        },
        "tax_costs": {
            "asset_rates": {"default": 0.4, "SPY": 0.2, "GLD": 0.3},
            "sell_blocked_tickers": [],
        },
    }


def test_spending_base_cash_is_not_a_taxable_disposal():
    doc = _candidate()
    before = deepcopy(doc)
    ev = evaluate(doc)["tax_costs"]["evaluation"]
    assert doc == before
    assert ev["estimated_tax"] == 0
    assert ev["estimated_trading_cost"] == 10
    assert ev["estimated_all_in_cost"] == 10
    row = next(row for row in ev["rows"] if row["ticker"] == "CASH")
    assert row["sell_weight"] == 0
    assert row["sell_value"] == 0
    assert row["rate"] == 0
    assert row["estimated_tax"] == 0
    assert row["blocked"] is False


def test_cash_model_rate_is_zero_even_with_positive_ordinary_income_assumption():
    law = {"asset_rates": {"ordinary": 0.42, "long_term": 0.22, "gold_long_term": 0.3}}
    rates = validated_asset_rates(law)
    assert rates["CASH"] == 0
    assert rates["default"] == 0.42
    assert rates["GLD"] == 0.3


@pytest.mark.parametrize("bad", [0.4, -0.2, False, True, "0", None, float("nan")])
def test_explicit_cash_rate_override_must_be_typed_zero(bad):
    law = {
        "asset_rates": {
            "ordinary": 0.4,
            "long_term": 0.2,
            "gold_long_term": 0.3,
            "by_ticker": {"CASH": bad},
        }
    }
    with pytest.raises(ValueError):
        validated_asset_rates(law)


@pytest.mark.parametrize("bad", [0.2, -0.5, False, True, "0", None, float("inf")])
def test_forged_cash_tax_evaluation_rate_rejected(bad):
    doc = _candidate()
    doc["tax_costs"]["asset_rates"]["CASH"] = bad
    with pytest.raises(ValueError, match="CASH.*tax rate"):
        evaluate(doc)


def test_explicit_zero_cash_rate_accepted():
    doc = _candidate()
    doc["tax_costs"]["asset_rates"]["CASH"] = 0.0
    assert evaluate(doc)["tax_costs"]["evaluation"]["estimated_tax"] == 0


def test_cash_lot_block_cannot_claim_taxable_missing_cash_inventory():
    doc = _candidate()
    doc["tax_costs"]["sell_blocked_tickers"] = ["CASH"]
    with pytest.raises(ValueError, match="CASH funding"):
        evaluate(doc)


def test_sale_of_real_non_cash_security_remains_taxed():
    doc = _candidate()
    doc["proposal"]["weights"] = [0.3, 0.2, 0.5]
    # A 10% reduction in SPY generates modeled security tax, not CASH tax.
    ev = evaluate(doc)["tax_costs"]["evaluation"]
    assert ev["estimated_tax"] == pytest.approx(200.0)
    assert next(r for r in ev["rows"] if r["ticker"] == "SPY")[
        "sell_value"
    ] == pytest.approx(1000.0)


def test_negative_currency_model_admission_is_not_added_to_tax_cost():
    doc = _candidate()
    doc["tax_costs"]["asset_rates"]["CASH"] = 0
    assert evaluate(doc)["tax_costs"]["evaluation_status"] == "complete"
    assert evaluate(doc)["tax_costs"]["evaluation"]["blocked_sales"] == []
