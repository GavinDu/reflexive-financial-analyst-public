"""#237 — typed policy and modeled-cost assumptions before SciPy HiGHS.

Passing these fixtures is not an independently attested fee, tax, policy,
source timestamp or broker fill.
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
                "es_budget": 0.10,
                "alpha": 0.95,
                "mu": [0.10, 0.0],
                "cost": [0.001, 0.0],
                "w_max": [1.0, 1.0],
            }
        },
        "tax_costs": {
            "asset_rates": {"SPY": 0.20, "CASH": 0, "default": 0.40},
            "sell_blocked_tickers": [],
        },
    }


def _assert_not_ready(doc, reason):
    prior = deepcopy(doc)
    output = apply(doc)
    assert doc == prior
    assert output["proposal"] == {"status": "not_ready", "reason_code": reason}
    assert "broker_execution_allowed" not in output["proposal"]


def test_explicit_typed_cost_and_policy_produce_real_highs_candidate():
    doc = _doc()
    snap = deepcopy(doc)
    out = apply(doc)["proposal"]
    assert doc == snap
    assert out["status"] == "candidate"
    assert out["tax_cost"] == pytest.approx(0.0)
    assert out["trading_cost"] > 0
    assert out["net_expected_return"] < out["expected_return"]
    assert "broker_execution_allowed" not in out


def test_missing_fee_estimate_is_not_an_implicit_zero_cost():
    doc = _doc()
    del doc["policy"]["allocation"]["cost"]
    _assert_not_ready(doc, "invalid_allocation_policy")


def test_explicit_zero_fee_vector_is_valid_research_hypothesis():
    doc = _doc()
    doc["policy"]["allocation"]["cost"] = [0, 0.0]
    out = apply(doc)["proposal"]
    assert out["status"] == "candidate"
    assert out["trading_cost"] == 0.0
    assert "broker_execution_allowed" not in out


@pytest.mark.parametrize(
    "field,bad",
    [
        ("cost", None),
        ("cost", 0.0),
        ("cost", "[0,0]"),
        ("cost", []),
        ("cost", [0.0]),
        ("cost", [0.0, 0.0, 0.0]),
        ("cost", [True, 0]),
        ("cost", ["0.001", 0]),
        ("cost", [-0.001, 0]),
        ("cost", [float("nan"), 0]),
        ("cost", [float("inf"), 0]),
        ("cost", [10**1000, 0]),
        ("w_max", [True, 1]),
        ("w_max", [1.01, 1]),
        ("w_max", [-0.1, 1]),
        ("w_max", [1]),
        ("w_max", [float("nan"), 1]),
        ("mu", None),
        ("mu", ["0.1", 0.0]),
        ("mu", [True, 0]),
        ("mu", [float("nan"), 0]),
        ("mu", [float("inf"), 0]),
        ("mu", [10**1000, 0]),
        ("mu", [0.1]),
    ],
)
def test_bad_policy_vector_refused_before_lp(field, bad):
    doc = _doc()
    doc["policy"]["allocation"][field] = bad
    _assert_not_ready(doc, "invalid_allocation_policy")


@pytest.mark.parametrize(
    "field,bad",
    [
        ("es_budget", True),
        ("es_budget", "0.1"),
        ("es_budget", -0.1),
        ("es_budget", 1.01),
        ("es_budget", float("nan")),
        ("es_budget", float("inf")),
        ("es_budget", 10**1000),
        ("alpha", False),
        ("alpha", 0),
        ("alpha", 1),
        ("alpha", "0.95"),
        ("alpha", float("nan")),
        ("alpha", float("inf")),
        ("alpha", 10**1000),
        ("turnover_cap", True),
        ("turnover_cap", "0.1"),
        ("turnover_cap", -1),
        ("turnover_cap", 3),
        ("turnover_cap", float("nan")),
        ("turnover_cap", 10**1000),
    ],
)
def test_invalid_risk_policy_scalar_fails_closed(field, bad):
    doc = _doc()
    doc["policy"]["allocation"][field] = bad
    _assert_not_ready(doc, "invalid_allocation_policy")


@pytest.mark.parametrize("bad", ["not a mapping", True, 0.1, [1]])
def test_malformed_policy_container_rejected(bad):
    doc = _doc()
    doc["policy"] = bad
    _assert_not_ready(doc, "invalid_allocation_policy")


@pytest.mark.parametrize(
    "bad",
    [
        None,
        False,
        True,
        "0.2",
        -0.2,
        1.1,
        float("nan"),
        float("inf"),
        10**1000,
    ],
)
def test_non_cash_tax_rate_must_be_typed_finite_fraction(bad):
    doc = _doc()
    doc["tax_costs"]["asset_rates"]["SPY"] = bad
    _assert_not_ready(doc, "invalid_tax_rates")


def test_missing_non_cash_tax_rate_and_default_cannot_imply_free_sale():
    doc = _doc()
    doc["tax_costs"]["asset_rates"] = {"CASH": 0}
    _assert_not_ready(doc, "invalid_tax_rates")


def test_explicit_asset_tax_rate_can_replace_missing_default():
    doc = _doc()
    doc["tax_costs"]["asset_rates"] = {"SPY": 0.0, "CASH": 0.0}
    assert apply(doc)["proposal"]["status"] == "candidate"


@pytest.mark.parametrize("bad", ["0.4", False, float("inf"), float("nan"), -0.5])
def test_unused_default_must_not_hide_poisoned_tax_rate(bad):
    doc = _doc()
    doc["tax_costs"]["asset_rates"]["default"] = bad
    _assert_not_ready(doc, "invalid_tax_rates")


@pytest.mark.parametrize(
    "blocked",
    [
        "SPY",
        ["SPY", "SPY"],
        [True],
        ["GLD"],
        [""],
        [" SPY"],
        {"SPY": True},
    ],
)
def test_tax_lot_block_list_requires_unique_real_book_assets(blocked):
    doc = _doc()
    doc["tax_costs"]["sell_blocked_tickers"] = blocked
    _assert_not_ready(doc, "invalid_tax_rates")


def test_explicit_cash_tax_override_still_denied():
    doc = _doc()
    doc["tax_costs"]["asset_rates"]["CASH"] = 0.4
    _assert_not_ready(doc, "invalid_cash_tax_rate")


def test_actual_security_sell_constraint_remains_after_policy_refactor():
    doc = _doc()
    doc["book"]["positions"][0]["weight"] = 0.8
    doc["book"]["positions"][1]["weight"] = 0.2
    # The second asset is a real risky holding, not the base USD CASH
    # funding bucket (whose price-return forecast must remain zero).
    doc["book"]["positions"][1]["ticker"] = "GLD"
    doc["strategic"]["assets"][1] = "GLD"
    doc["scenarios"]["assets"][1] = "GLD"
    doc["tax_costs"]["asset_rates"].pop("CASH")
    doc["tax_costs"]["asset_rates"]["GLD"] = 0.0
    doc["policy"]["allocation"]["mu"] = [0.0, 0.8]
    out = apply(doc)["proposal"]
    assert out["status"] == "candidate"
    assert out["tax_cost"] > 0
