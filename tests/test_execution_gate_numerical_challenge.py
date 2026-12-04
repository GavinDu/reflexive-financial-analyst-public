"""P25 principal quant challenge: independent gate never tolerates deficits.

Only safe offline paper-plan checks; does not grant signed operator authority,
risk-on paper releases or any broker access.
"""
from copy import deepcopy

import pytest

from rfa.execution_gate import apply


def _doc():
    return {
        "schema": "rfa/1",
        "gate": {"act": True},
        "policy": {"constraints": {"cash_floor": 0}},
        "book": {"total_market_value": 100.0, "positions": [
            {"ticker": "SPY", "quantity": 1.0, "market_value": 100.0},
            {"ticker": "CASH", "market_value": 0.0},
        ]},
        "order_plan": {"mode": "paper_only", "status": "candidate_paper_only",
                       "orders": [{"order_id": "one", "symbol": "SPY",
                                   "side": "SELL", "quantity": 1.0,
                                   "limit_price": 1.0}]},
    }


def _gate(doc):
    result = apply(doc)["execution_gate"]
    assert result["broker_execution_allowed"] is False
    return result


def test_valid_sell_only_plan_keeps_existing_signed_workflow_compatible():
    result = _gate(_doc())
    assert result["paper_plan_valid"]
    assert result["reason_codes"] == ["paper_safety_checks_passed"]


def test_fractional_buy_above_zero_cash_cannot_hide_inside_cent_tolerance():
    doc = _doc()
    doc["order_plan"]["orders"][0].update(
        side="BUY", quantity=0.001, limit_price=1)
    result = _gate(doc)
    assert result["paper_plan_valid"] is False
    assert "cash_reservation_exceeded" in result["reason_codes"]


def test_fractional_oversell_cannot_hide_inside_share_tolerance():
    doc = _doc()
    doc["order_plan"]["orders"][0]["quantity"] = 1.000000005
    result = _gate(doc)
    assert result["paper_plan_valid"] is False
    assert "sellable_quantity_exceeded" in result["reason_codes"]


def test_subnormal_order_never_grants_costless_shares():
    doc = _doc()
    doc["order_plan"]["orders"][0].update(
        side="BUY", quantity=1e-320, limit_price=1e-320)
    result = _gate(doc)
    assert result["paper_plan_valid"] is False
    assert "invalid_order" in result["reason_codes"]


def test_pending_buy_overdraft_blocks_unrelated_valid_sell():
    doc = _doc()
    doc["open_orders"] = [
        {"symbol": "BTC", "side": "BUY", "remaining_quantity": 0.01,
         "limit_price": 1}]
    result = _gate(doc)
    assert result["paper_plan_valid"] is False
    assert "pending_buy_reservations_exceed_cash" in result["reason_codes"]


def test_pending_sells_overinventory_block_unrelated_buy():
    doc = _doc()
    doc["book"]["positions"][0]["market_value"] = 50.0
    doc["book"]["positions"][1]["market_value"] = 50.0
    doc["order_plan"]["orders"] = [
        {"order_id": "buy-gl", "symbol": "GLD", "side": "BUY",
         "quantity": 0.01, "limit_price": 10.0}]
    doc["open_orders"] = [
        {"symbol": "SPY", "side": "SELL", "remaining_quantity": 2.0,
         "limit_price": 20.0}]
    result = _gate(doc)
    assert result["paper_plan_valid"] is False
    assert "pending_sells_exceed_inventory" in result["reason_codes"]


def test_paper_book_cash_above_total_is_never_reconciled_by_cent_slack():
    doc = _doc()
    doc["book"]["positions"][1]["market_value"] = 100.005
    result = _gate(doc)
    assert result["paper_plan_valid"] is False
    assert "invalid_paper_book_or_cash_policy" in result["reason_codes"]


def test_pending_subnormal_buy_cannot_disappear_from_reservations():
    doc = _doc()
    doc["open_orders"] = [
        {"symbol": "BTC", "side": "BUY", "remaining_quantity": 1e-320,
         "limit_price": 1e-320}]
    result = _gate(doc)
    assert result["paper_plan_valid"] is False
    assert "malformed_open_order_ledger" in result["reason_codes"]


@pytest.mark.parametrize("mutate", [
    lambda d: d["order_plan"]["orders"][0].update(quantity=float("nan")),
    lambda d: d["order_plan"]["orders"][0].update(quantity=float("inf")),
])
def test_nonfinite_order_stays_blocked(mutate):
    doc = _doc()
    mutate(doc)
    assert _gate(doc)["paper_plan_valid"] is False


def test_gate_replay_is_deterministic_and_never_mutates_source():
    doc = _doc()
    original = deepcopy(doc)
    assert apply(doc) == apply(doc)
    assert doc == original
