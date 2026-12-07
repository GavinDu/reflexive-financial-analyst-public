"""Atomic #75: existing paper-order reservations in the last-hop risk screen.

Synthetic numerical fixtures, not authenticated broker order inventory.
"""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from rfa.execution_gate import apply as execution_gate
from rfa.orders import apply as orders

ROOT = Path(__file__).resolve().parents[1]


def _doc():
    return {
        "schema": "rfa/1",
        "asof": "2026-11-06T15:00:00Z",
        "book": {
            "asof": "2026-11-06T14:55:00Z",
            "total_market_value": 10000,
            "positions": [
                {"ticker": "SPY", "quantity": 60, "market_value": 6000, "weight": 0.6},
                {"ticker": "GLD", "quantity": 10, "market_value": 2000, "weight": 0.2},
                {"ticker": "CASH", "market_value": 2000, "weight": 0.2},
            ],
        },
        "policy": {
            "allocation": {"es_budget": 0.10, "alpha": 0.95},
            "gate": {"halt_new_risk": False},
            "final_target_risk": {
                "min_cash_weight": 0.10,
                "max_single_risky_weight": 0.8,
                "max_gross_leverage": 1.0,
                "max_scenario_cvar_loss": 0.10,
                "tail_confidence": 0.95,
                "max_quote_age_seconds": 900,
                "min_scenarios": 20,
            },
            "constraints": {"cash_floor": 0.10},
            "execution": {"max_quote_age_seconds": 900, "min_trade_notional": 25},
        },
        "proposal": {
            "status": "candidate",
            "assets": ["SPY", "GLD", "CASH"],
            "weights": [0.5, 0.3, 0.2],
        },
        "scenarios": {
            "assets": ["SPY", "GLD", "CASH"],
            "returns": [[-0.03, -0.02, 0.0] for _ in range(3)]
            + [[0.01, 0.01, 0.0] for _ in range(37)],
        },
        "quotes": {
            "SPY": {"bid": 99.95, "ask": 100.05, "asof": "2026-11-06T14:59:00Z"},
            "GLD": {"bid": 199.95, "ask": 200.05, "asof": "2026-11-06T14:59:00Z"},
        },
        "gate": {"act": True, "broker_execution_allowed": True},
    }


def _pending(symbol, side, qty, price):
    return {
        "symbol": symbol,
        "side": side,
        "remaining_quantity": qty,
        "limit_price": price,
    }


def _new_gld_only():
    doc = _doc()
    doc["proposal"]["weights"] = [0.6, 0.3, 0.1]
    return doc


def test_clean_complete_paper_plan_remains_non_authorizing():
    doc = _doc()
    before = deepcopy(doc)
    output = execution_gate(orders(doc))
    assert doc == before
    status = output["execution_gate"]
    assert status["paper_plan_valid"] is True
    assert status["available_uncommitted_cash"] == 1000.0
    assert status["pending_buy_reserved_notional"] == 0
    assert status["pending_sell_reserved_quantity"] == {}
    assert status["original_broker_reservations_attested"] is False
    for node in (output, output["gate"], output["order_plan"], status):
        assert node.get("broker_execution_allowed") is False
        assert node.get("new_risk_authorized") is False
    assert status["order_submission_authorized"] is False


def test_existing_buy_consumes_cash_before_new_buy_budget_and_denies_paper_valid():
    doc = _new_gld_only()
    doc["open_orders"] = [_pending("SPY", "BUY", 2, 100)]
    before = deepcopy(doc)
    plan = orders(doc)
    assert plan["order_plan"]["status"] == "candidate_paper_only"
    output = execution_gate(plan)
    assert doc == before
    status = output["execution_gate"]
    assert status["pending_buy_reserved_notional"] == 200.0
    assert status["available_uncommitted_cash"] == 800.0
    assert status["reserved_buy_notional"] <= 800.011
    assert status["paper_plan_valid"] is False
    assert "existing_open_orders_require_reconciliation" in status["reason_codes"]
    assert status["broker_execution_allowed"] is False


def test_existing_sell_that_exceeds_owned_shares_is_a_specific_fail_closed_reason():
    doc = _new_gld_only()
    doc["open_orders"] = [_pending("SPY", "SELL", 61, 100)]
    output = execution_gate(orders(doc))["execution_gate"]
    assert output["pending_sell_reserved_quantity"] == {"SPY": 61.0}
    assert "existing_sell_reservation_exceeds_inventory" in output["reason_codes"]
    assert "sellable_quantity_exceeded" in output["reason_codes"]
    assert output["paper_plan_valid"] is False


def test_new_and_existing_sell_reservations_cannot_double_sell_inventory():
    original = _doc()
    new = orders(original)
    assert new["order_plan"]["status"] == "candidate_paper_only"
    assert any(
        o["side"] == "SELL" and o["symbol"] == "SPY"
        for o in new["order_plan"]["orders"]
    )
    # Adding a pending order to an existing plan makes it non-canonical;
    # the independent cash/quantity screen must independently detect overlap.
    new["open_orders"] = [_pending("SPY", "SELL", 59.0, 100)]
    status = execution_gate(new)["execution_gate"]
    assert status["paper_plan_valid"] is False
    assert "order_intents_not_canonical" in status["reason_codes"]
    assert "sellable_quantity_exceeded" in status["reason_codes"]


@pytest.mark.parametrize(
    "bad",
    [
        [_pending("UNKNOWN", "BUY", 1, 100)],
        [_pending("CASH", "BUY", 1, 100)],
        [_pending("SPY", "BUY", True, 100)],
        [_pending("SPY", "BUY", "2", 100)],
        [_pending("SPY", "BUY", 1, float("inf"))],
        [_pending("SPY", "BUY", float("nan"), 100)],
        [_pending("SPY", "BUY", 1e308, 1e308)],
        [_pending("SPY", "BUY", -1, 100)],
        [_pending("SPY", "SELL", 1, -100)],
        ["not-an-order"],
        {},
        None,
    ],
)
def test_malformed_existing_order_inventory_is_never_paper_valid(bad):
    doc = _new_gld_only()
    doc["open_orders"] = bad
    plan = orders(doc)
    result = execution_gate(plan)["execution_gate"]
    assert result["paper_plan_valid"] is False
    assert "malformed_existing_open_order_inventory" in result["reason_codes"]
    # Fail-closed *metrics*, not just a fail-closed Boolean: reservations
    # cannot be treated as zero when the pending source is uninterpretable.
    assert result["pending_buy_reserved_notional"] is None
    assert result["pending_sell_reserved_quantity"] is None
    assert result["available_uncommitted_cash"] == 0
    assert result["broker_execution_allowed"] is False
    assert result["order_submission_authorized"] is False


def test_existing_buy_reservations_cannot_exceed_starting_free_cash():
    doc = _new_gld_only()
    doc["open_orders"] = [_pending("SPY", "BUY", 12, 100)]
    status = execution_gate(orders(doc))["execution_gate"]
    assert "existing_buy_reservations_exceed_cash" in status["reason_codes"]
    assert status["pending_buy_reserved_notional"] == 1200
    assert status["available_uncommitted_cash"] == 0
    assert status["paper_plan_valid"] is False


def test_installed_execution_gate_uses_same_model_reservations_and_denies():
    doc = _new_gld_only()
    doc["open_orders"] = [_pending("SPY", "BUY", 2, 100)]
    planned = orders(doc)
    raw = subprocess.run(
        [sys.executable, "scripts/rfa-execution-gate"],
        cwd=ROOT,
        input=json.dumps(planned),
        text=True,
        capture_output=True,
        check=True,
    )
    parsed = json.loads(raw.stdout)
    assert parsed == execution_gate(planned)
    status = parsed["execution_gate"]
    assert status["available_uncommitted_cash"] == 800
    assert "existing_open_orders_require_reconciliation" in status["reason_codes"]
    assert status["broker_execution_allowed"] is False


def test_corrupt_cash_snapshot_denied_without_unhandled_arithmetic_exception():
    doc = _doc()
    doc["book"]["positions"][2]["market_value"] = "not cash"
    status = execution_gate(orders(doc))["execution_gate"]
    assert status["paper_plan_valid"] is False
    assert "invalid_or_negative_uncommitted_cash" in status["reason_codes"]
    assert status["broker_execution_allowed"] is False


@pytest.mark.parametrize(
    "bad",
    [
        None,
        False,
        0,
        "",
        {},
        {"orders": []},
        [_pending("UNKNOWN", "BUY", 1, 100)],
        [_pending("CASH", "BUY", 1, 100)],
        [_pending("SPY", "BUY", 1, 100)] * 1001,
        [{**_pending("SPY", "BUY", 1, 100), "order_id": True}],
        [
            {**_pending("SPY", "BUY", 1, 100), "order_id": "same"},
            {**_pending("SPY", "SELL", 1, 100), "order_id": "same"},
        ],
    ],
)
def test_atomic_97_planner_rejects_explicit_falsey_pending_inventory(bad):
    doc = _doc()
    doc["open_orders"] = bad
    original = deepcopy(doc)
    result = orders(doc)
    assert doc == original
    plan = result["order_plan"]
    assert plan["status"] == "not_ready"
    assert plan["reason_code"] == "malformed_existing_open_order"
    assert plan["orders"] == []
    assert plan["broker_execution_allowed"] is False
    assert plan["order_submission_authorized"] is False
    final = execution_gate(result)["execution_gate"]
    assert final["paper_plan_valid"] is False
    assert final["broker_execution_allowed"] is False


@pytest.mark.parametrize("bad", [None, {}, False, ""])
def test_atomic_97_installed_orders_cli_blocks_falsey_pending_inventory(bad):
    doc = _doc()
    doc["open_orders"] = bad
    result = subprocess.run(
        [sys.executable, "scripts/rfa-orders"],
        cwd=ROOT,
        input=json.dumps(doc),
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(result.stdout)
    assert parsed == orders(doc)
    assert parsed["order_plan"]["reason_code"] == "malformed_existing_open_order"
    assert parsed["order_plan"]["orders"] == []
    assert parsed["broker_execution_allowed"] is False


def test_atomic_97_omitted_or_empty_valid_pending_list_keeps_same_paper_plan():
    doc = _doc()
    first = orders(doc)
    doc["open_orders"] = []
    second = orders(doc)
    assert first["order_plan"] == second["order_plan"]
    assert second["order_plan"]["status"] == "candidate_paper_only"
    assert second["order_plan"]["broker_execution_allowed"] is False
    assert second["order_plan"]["order_submission_authorized"] is False
    assert execution_gate(second)["execution_gate"]["paper_plan_valid"] is True


def test_atomic_97_valid_pending_buy_still_reserves_cash_and_blocks_same_symbol():
    doc = _doc()
    doc["open_orders"] = [{**_pending("SPY", "BUY", 1, 100), "order_id": "pending-one"}]
    planned = orders(doc)["order_plan"]
    assert planned["status"] == "candidate_paper_only"
    assert {"symbol": "SPY", "reason_code": "open_order_requires_reconciliation"} in (
        planned["blocked"]
    )
    assert planned["reserved_buy_notional"] <= 900.011
    assert planned["broker_execution_allowed"] is False
