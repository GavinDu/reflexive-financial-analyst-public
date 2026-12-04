"""P34 quant challenger: whole-book NAV and explicit pending-order custody.

No test constitutes authenticated custodian or source data; the gate remains
a research-only numerical screen with broker_execution_allowed=False.
"""
from copy import deepcopy

import pytest

from rfa.execution_gate import apply as independent_gate
from rfa.orders import apply as order_plan


def _document():
    return {
        "schema": "rfa/1", "asof": "2026-11-11T15:00:00Z",
        "gate": {"act": True},
        "proposal": {"status": "candidate", "assets": ["SPY", "GLD", "CASH"],
                     "weights": [0.5, 0.3, 0.2]},
        "book": {
            "asof": "2026-11-11T14:55:00Z",
            "total_market_value": 10000.0,
            "positions": [
                {"ticker": "SPY", "quantity": 50, "market_value": 5000.0},
                {"ticker": "GLD", "quantity": 10, "market_value": 2000.0},
                {"ticker": "CASH", "market_value": 3000.0},
            ],
        },
        "quotes": {
            "SPY": {"bid": 99.9, "ask": 100.1,
                    "asof": "2026-11-11T14:59:00Z"},
            "GLD": {"bid": 199.9, "ask": 200.1,
                    "asof": "2026-11-11T14:59:00Z"},
        },
        "policy": {"constraints": {"cash_floor": 0.1},
                   "execution": {"commission_bps": 2,
                                 "max_quote_age_seconds": 900}},
        "order_plan": {
            "mode": "paper_only", "status": "candidate_paper_only",
            "orders": [
                {"order_id": "b1", "symbol": "SPY", "side": "BUY",
                 "quantity": 2, "limit_price": 100, "commission_bps": 2},
            ],
        },
    }


def _guard(doc):
    gate = independent_gate(doc)["execution_gate"]
    assert gate["broker_execution_allowed"] is False
    return gate


def test_complete_balanced_book_passes_numeric_guard_without_granting_broker():
    gate = _guard(_document())
    assert gate["paper_plan_valid"] is True
    assert gate["reserved_buy_cash_with_commission"] == pytest.approx(200.04)


@pytest.mark.parametrize("mutate", [
    lambda d: d["book"]["positions"][1].update(market_value=3000.0),
    lambda d: d["book"]["positions"][1].update(market_value=-1.0),
    lambda d: d["book"]["positions"][1].update(market_value=float("nan")),
    lambda d: d["book"]["positions"][1].update(market_value=float("inf")),
    lambda d: d["book"]["positions"][1].update(quantity=-1),
    lambda d: d["book"]["positions"][1].update(quantity="10"),
    lambda d: d["book"]["positions"][1].update(quantity=float("inf")),
    lambda d: d["book"]["positions"][1].pop("quantity"),
    lambda d: d["book"]["positions"][1].pop("market_value"),
    lambda d: d["book"]["positions"][2].update(market_value=3100.0),
    lambda d: d["book"].update(total_market_value=10001.0),
])
def test_unrelated_asset_or_fake_nav_cannot_approve_candidate(mutate):
    doc = _document()
    mutate(doc)
    result = _guard(doc)
    assert result["paper_plan_valid"] is False
    assert "invalid_paper_book_or_cash_policy" in result["reason_codes"]


@pytest.mark.parametrize("pending", [None, 0, False, "", {}, (), "none"])
def test_explicit_malformed_open_order_inventory_never_means_none(pending):
    doc = _document()
    doc["open_orders"] = pending
    gate = _guard(doc)
    assert gate["paper_plan_valid"] is False
    assert "malformed_open_order_ledger" in gate["reason_codes"]
    planner = order_plan(doc)["order_plan"]
    assert planner["status"] == "not_ready"
    assert planner["reason_code"] == "malformed_quote_or_open_order_inventory"
    assert planner["orders"] == []


def test_missing_optional_open_orders_is_allowed_but_not_authorized():
    doc = _document()
    assert "open_orders" not in doc
    gate = _guard(doc)
    assert gate["paper_plan_valid"]
    assert not gate["broker_execution_allowed"]


def test_extra_phantom_nontraded_holdings_are_never_ignored():
    doc = _document()
    doc["book"]["positions"].append(
        {"ticker": "BTC", "quantity": 1, "market_value": 500})
    gate = _guard(doc)
    assert gate["paper_plan_valid"] is False
    assert "invalid_paper_book_or_cash_policy" in gate["reason_codes"]


def test_existing_cash_and_holdings_are_not_changed_by_checks():
    doc = _document()
    original = deepcopy(doc)
    assert independent_gate(doc) == independent_gate(doc)
    assert order_plan(doc) == order_plan(doc)
    assert doc == original
