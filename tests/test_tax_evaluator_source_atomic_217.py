"""#217 — the tax evaluator cannot truncate holdings or fabricate free trading."""

from __future__ import annotations

from copy import deepcopy

import pytest

from rfa.tax import evaluate


def _doc():
    return {
        "schema": "rfa/1",
        "book": {
            "total_market_value": 10000.0,
            "positions": [
                {"ticker": "SPY", "weight": 0.6, "market_value": 6000.0},
                {"ticker": "GLD", "weight": 0.2, "market_value": 2000.0},
                {"ticker": "CASH", "weight": 0.2, "market_value": 2000.0},
            ],
        },
        "proposal": {
            "status": "candidate",
            "assets": ["SPY", "GLD", "CASH"],
            "weights": [0.5, 0.3, 0.2],
            "trading_cost": 0.001,
        },
        "tax_costs": {
            "asset_rates": {"default": 0.2, "SPY": 0.25, "GLD": 0.3},
            "sell_blocked_tickers": [],
        },
    }


def test_valid_candidate_reconciles_model_costs_without_modifying_input():
    doc = _doc()
    snapshot = deepcopy(doc)
    ev = evaluate(doc)["tax_costs"]["evaluation"]
    assert doc == snapshot
    assert ev["blocked_sales"] == []
    assert ev["estimated_tax"] == pytest.approx(250)
    assert ev["estimated_trading_cost"] == pytest.approx(10)
    assert ev["estimated_all_in_cost"] == pytest.approx(260)
    assert [row["ticker"] for row in ev["rows"]] == ["SPY", "GLD", "CASH"]


@pytest.mark.parametrize(
    "weights",
    [
        [],
        [0.5],
        [0.5, 0.5],
        [0.5, 0.3, 0.2, 0.0],
    ],
)
def test_candidate_weight_truncation_or_extra_weights_fails_closed(weights):
    doc = _doc()
    doc["proposal"]["weights"] = weights
    with pytest.raises(ValueError, match="lengths differ"):
        evaluate(doc)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        False,
        True,
        "0.001",
        "",
        float("nan"),
        float("inf"),
        -0.01,
        1.1,
        10**1000,
    ],
)
def test_missing_or_coercive_trading_cost_is_not_zero(bad):
    doc = _doc()
    doc["proposal"]["trading_cost"] = bad
    with pytest.raises(ValueError, match="trading cost"):
        evaluate(doc)


def test_omitted_trading_cost_is_not_inferred_free():
    doc = _doc()
    del doc["proposal"]["trading_cost"]
    with pytest.raises(ValueError, match="trading cost is missing"):
        evaluate(doc)


@pytest.mark.parametrize(
    "assets,weights,pattern",
    [
        (["SPY", "SPY", "CASH"], [0.5, 0.3, 0.2], "duplicate candidate"),
        (["SPY", "spy", "CASH"], [0.5, 0.3, 0.2], "duplicate candidate"),
        (["SPY", "CASH"], [0.8, 0.2], "omitted an existing"),
        (["SPY", "GLD", True], [0.5, 0.3, 0.2], "symbols must be typed"),
    ],
)
def test_duplicate_untyped_or_omitted_assets_rejected(assets, weights, pattern):
    doc = _doc()
    doc["proposal"].update(assets=assets, weights=weights)
    with pytest.raises(ValueError, match=pattern):
        evaluate(doc)


@pytest.mark.parametrize(
    "bad",
    [
        False,
        True,
        "0.5",
        None,
        -0.1,
        float("nan"),
        float("inf"),
    ],
)
def test_target_weights_must_be_typed_finite_nonnegative(bad):
    doc = _doc()
    doc["proposal"]["weights"][0] = bad
    with pytest.raises(ValueError, match="target weight"):
        evaluate(doc)


def test_weights_need_to_be_funded():
    doc = _doc()
    doc["proposal"]["weights"] = [0.1, 0.3, 0.2]
    with pytest.raises(ValueError, match="funded"):
        evaluate(doc)


@pytest.mark.parametrize(
    "bad",
    [
        False,
        True,
        "10000",
        None,
        0.0,
        -1.0,
        float("inf"),
    ],
)
def test_book_nav_must_be_positive_typed_finite(bad):
    doc = _doc()
    doc["book"]["total_market_value"] = bad
    with pytest.raises(ValueError, match="book NAV"):
        evaluate(doc)


@pytest.mark.parametrize(
    "bad",
    [
        False,
        True,
        "0.6",
        None,
        float("nan"),
        -0.1,
    ],
)
def test_book_weight_must_be_typed_and_finite(bad):
    doc = _doc()
    doc["book"]["positions"][0]["weight"] = bad
    with pytest.raises(ValueError, match="prior weight"):
        evaluate(doc)


def test_book_position_symbol_missing_from_proposal_is_not_silent_sale():
    doc = _doc()
    doc["book"]["positions"].append(
        {"ticker": "TLT", "weight": 0.1, "market_value": 1000.0}
    )
    doc["book"]["positions"][0]["weight"] = 0.5
    doc["book"]["positions"][0]["market_value"] = 5000.0
    with pytest.raises(ValueError, match="omitted an existing"):
        evaluate(doc)


def test_a_new_buy_only_asset_does_not_create_fake_tax():
    doc = _doc()
    doc["proposal"]["assets"].append("TLT")
    doc["proposal"]["weights"] = [0.5, 0.2, 0.2, 0.1]
    ev = evaluate(doc)["tax_costs"]["evaluation"]
    assert len(ev["rows"]) == 4
    assert ev["rows"][-1]["sell_value"] == 0.0
    assert ev["estimated_tax"] == pytest.approx(250)


def test_blocked_actual_sale_stays_blocked_without_invented_zero_tax():
    doc = _doc()
    doc["tax_costs"]["sell_blocked_tickers"] = ["SPY"]
    ev = evaluate(doc)["tax_costs"]["evaluation"]
    assert ev["blocked_sales"] == ["SPY"]
    assert ev["estimated_tax"] is None
    assert ev["estimated_all_in_cost"] is None
    assert ev["estimated_trading_cost"] == pytest.approx(10)


@pytest.mark.parametrize(
    "bad",
    [
        -0.1,
        False,
        "0.2",
        float("nan"),
        float("inf"),
        2.0,
    ],
)
def test_bad_model_tax_rates_are_not_coerced_into_estimates(bad):
    doc = _doc()
    doc["tax_costs"]["asset_rates"]["SPY"] = bad
    with pytest.raises(ValueError, match="tax rate"):
        evaluate(doc)


def test_sale_without_rate_evidence_is_not_fabricated_tax_free():
    doc = _doc()
    doc["tax_costs"]["asset_rates"] = {}
    with pytest.raises(ValueError, match="lacks an explicit modeled rate"):
        evaluate(doc)


def test_not_applicable_proposal_retains_legacy_research_only_status():
    doc = _doc()
    doc["proposal"]["status"] = "not_candidate"
    assert evaluate(doc)["tax_costs"]["evaluation_status"] == "not_applicable"


@pytest.mark.parametrize("missing", [[], None, False])
def test_candidate_without_real_asset_inventory_is_not_not_applicable(missing):
    doc = _doc()
    doc["proposal"]["assets"] = missing
    with pytest.raises(ValueError, match="asset/weight lengths differ"):
        evaluate(doc)


@pytest.mark.parametrize("bad", [None, False, [], "", 0])
def test_explicit_falsy_tax_cost_mapping_is_not_ignored(bad):
    doc = _doc()
    doc["tax_costs"] = bad
    with pytest.raises(ValueError, match="tax and proposal inputs must be mappings"):
        evaluate(doc)


@pytest.mark.parametrize("bad", [None, False, "6000", -1.0, float("nan"), float("inf")])
def test_book_market_values_must_be_typed_nonnegative_and_complete(bad):
    doc = _doc()
    doc["book"]["positions"][0]["market_value"] = bad
    with pytest.raises(ValueError, match="prior market value"):
        evaluate(doc)


def test_market_values_cannot_disagree_with_book_nav():
    doc = _doc()
    doc["book"]["positions"][0]["market_value"] += 100.0
    with pytest.raises(ValueError, match="market values do not reconcile"):
        evaluate(doc)


def test_prior_weights_cannot_disagree_with_reconciled_book_values():
    doc = _doc()
    doc["book"]["positions"][0]["weight"] = 0.5
    doc["book"]["positions"][1]["weight"] = 0.3
    with pytest.raises(ValueError, match="weights mismatch market value"):
        evaluate(doc)


@pytest.mark.parametrize("bad", [None, 0, 1, "true", "false", "", [], {}, float("nan")])
def test_untrusted_risk_repair_truthiness_does_not_forge_exemption(bad):
    doc = _doc()
    doc["proposal"]["risk_budget_repair"] = bad
    with pytest.raises(ValueError, match="risk_budget_repair"):
        evaluate(doc)


@pytest.mark.parametrize("flag", [False, True])
def test_explicit_boolean_risk_repair_is_not_silently_coerced(flag):
    doc = _doc()
    doc["proposal"]["risk_budget_repair"] = flag
    actual = evaluate(doc)["tax_costs"]["evaluation"]["risk_budget_exempt"]
    assert actual is flag


def test_missing_risk_repair_flag_remains_false_by_default():
    doc = _doc()
    assert "risk_budget_repair" not in doc["proposal"]
    assert evaluate(doc)["tax_costs"]["evaluation"]["risk_budget_exempt"] is False
