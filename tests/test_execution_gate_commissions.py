"""P31 challenger: all-in paper BUY funding needs explicit fee evidence."""
import pytest

from rfa.execution_gate import apply as independent_gate
from rfa.orders import apply as propose_orders


def _gate_doc(*, cash=1000, total=1000, qty=10, price=100, fee=2):
    return {
        "gate": {"act": True},
        "book": {"total_market_value": total, "positions": [
            {"ticker": "SPY", "quantity": 0, "market_value": 0},
            {"ticker": "CASH", "market_value": cash},
        ]},
        "policy": {"constraints": {"cash_floor": 0}},
        "order_plan": {"status": "candidate_paper_only", "mode": "paper_only",
                       "orders": [{"order_id": "x", "symbol": "SPY", "side": "BUY",
                                   "quantity": qty, "limit_price": price,
                                   "commission_bps": fee}]},
    }


def test_buy_gross_fits_but_fee_overdraw_is_blocked():
    gate = independent_gate(_gate_doc())["execution_gate"]
    assert gate["reserved_buy_notional"] == 1000
    assert gate["reserved_buy_cash_with_commission"] == pytest.approx(1000.2)
    assert gate["paper_plan_valid"] is False
    assert "cash_reservation_exceeded" in gate["reason_codes"]


def test_missing_fee_never_certifies_buy_as_affordable():
    doc = _gate_doc(cash=2000, total=2000)
    del doc["order_plan"]["orders"][0]["commission_bps"]
    gate = independent_gate(doc)["execution_gate"]
    assert not gate["paper_plan_valid"]
    assert "missing_or_invalid_buy_commission" in gate["reason_codes"]


@pytest.mark.parametrize("fee", [-1, "2", True, float("nan"), float("inf"), 1001])
def test_malformed_buy_fee_fails_closed(fee):
    gate = independent_gate(_gate_doc(cash=5000, total=5000, fee=fee))[
        "execution_gate"]
    assert not gate["paper_plan_valid"]
    assert "missing_or_invalid_buy_commission" in gate["reason_codes"]


def test_pending_buy_fee_is_reserved_and_blocks_candidate():
    doc = _gate_doc(cash=1000, total=1000, qty=1, price=100, fee=0)
    doc["open_orders"] = [{"symbol": "GLD", "side": "BUY",
                           "remaining_quantity": 9, "limit_price": 100,
                           "commission_bps": 1000}]
    gate = independent_gate(doc)["execution_gate"]
    assert gate["pending_buy_notional"] == 900
    assert gate["pending_buy_cash_with_commission"] == pytest.approx(990)
    assert "cash_reservation_exceeded" in gate["reason_codes"]
    assert gate["available_uncommitted_cash"] == pytest.approx(10)


def test_pending_buy_missing_fee_rejects_unrelated_sell():
    doc = _gate_doc()
    doc["order_plan"]["orders"][0].update(side="SELL", quantity=1)
    doc["open_orders"] = [{"symbol": "GLD", "side": "BUY",
                           "remaining_quantity": 1, "limit_price": 10}]
    gate = independent_gate(doc)["execution_gate"]
    assert not gate["paper_plan_valid"]
    assert "missing_or_invalid_pending_buy_commission" in gate["reason_codes"]


def _planner_doc():
    return {
        "asof": "2026-11-11T15:00:00Z",
        "proposal": {"status": "candidate", "assets": ["GLD", "CASH"],
                     "weights": [0.5, 0.5]},
        "gate": {"act": True},
        "policy": {"constraints": {"cash_floor": 0},
                   "execution": {"commission_bps": 1000,
                                 "max_quote_age_seconds": 900,
                                 "min_trade_notional": 1}},
        "book": {"asof": "2026-11-11T14:55:00Z",
                 "total_market_value": 2000,
                 "positions": [{"ticker": "CASH", "market_value": 2000},
                               {"ticker": "GLD", "quantity": 0,
                                "market_value": 0}]},
        "quotes": {"GLD": {"bid": 99.9, "ask": 100.1,
                            "asof": "2026-11-11T14:59:00Z"}},
    }


def test_order_planner_rejects_missing_fee_policy():
    doc = _planner_doc()
    del doc["policy"]["execution"]["commission_bps"]
    plan = propose_orders(doc)["order_plan"]
    assert plan["orders"] == []
    assert plan["reason_code"] == "missing_or_invalid_execution_policy"


def test_order_planner_sizes_to_all_in_fee_and_labels_source():
    doc = _planner_doc()
    plan = propose_orders(doc)["order_plan"]
    assert plan["status"] == "candidate_paper_only"
    assert plan["orders"]
    assert all(o["commission_bps"] == 1000 for o in plan["orders"])
    assert plan["commission_source"] == "explicit_policy_model_not_observed_cost"
    assert plan["reserved_buy_cash_with_commission"] <= 2000
    gate = independent_gate({**doc, "order_plan": plan})["execution_gate"]
    assert gate["paper_plan_valid"]
    assert gate["reserved_buy_cash_with_commission"] <= 2000
    assert gate["broker_execution_allowed"] is False
