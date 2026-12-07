"""Epic #2 atomic #73 — explicit finite risky inventory, still research-only."""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from rfa.execution_gate import apply as execution_gate
from rfa.gate import apply as gate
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
                {"ticker": "SPY", "weight": 0.6, "market_value": 6000, "quantity": 60},
                {"ticker": "GLD", "weight": 0.2, "market_value": 2000, "quantity": 10},
                {"ticker": "CASH", "weight": 0.2, "market_value": 2000},
            ],
        },
        "policy": {
            "allocation": {"es_budget": 0.1, "alpha": 0.95},
            "gate": {"halt_new_risk": False},
            "constraints": {"cash_floor": 0.1},
            "final_target_risk": {
                "min_cash_weight": 0.1,
                "max_single_risky_weight": 0.8,
                "max_gross_leverage": 1.0,
                "max_scenario_cvar_loss": 0.1,
                "tail_confidence": 0.95,
                "max_quote_age_seconds": 900,
                "min_scenarios": 20,
            },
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


@pytest.mark.parametrize(
    "bad",
    [
        None,
        True,
        False,
        "10",
        {"qty": 10},
        -1,
        -0.001,
        0,
        float("nan"),
        float("inf"),
        float("-inf"),
        10**400,
    ],
)
@pytest.mark.parametrize("ticker", ["SPY", "GLD"])
def test_incomplete_unowned_risky_inventory_never_passes_gate(ticker, bad):
    doc = _doc()
    next(p for p in doc["book"]["positions"] if p["ticker"] == ticker)["quantity"] = bad
    original = deepcopy(doc)
    screen = gate(doc)["gate"]
    assert repr(doc) == repr(original)
    assert screen["research_risk_screen_passed"] is False
    assert "missing_or_invalid_final_target_evidence" in screen["reason_codes"]
    assert screen["act"] is False
    assert screen["broker_execution_allowed"] is False
    assert screen["new_risk_authorized"] is False
    generated = orders(doc)
    assert generated["order_plan"]["orders"] == []
    assert generated["order_plan"]["order_submission_authorized"] is False
    final = execution_gate(generated)["execution_gate"]
    assert not final["paper_plan_valid"]
    assert not final["broker_execution_allowed"]


@pytest.mark.parametrize("ticker", ["SPY", "GLD"])
def test_missing_quantity_fails_same_way(ticker):
    doc = _doc()
    next(p for p in doc["book"]["positions"] if p["ticker"] == ticker).pop("quantity")
    assert (
        "missing_or_invalid_final_target_evidence" in gate(doc)["gate"]["reason_codes"]
    )
    assert not gate(doc)["gate"]["research_risk_screen_passed"]
    assert orders(doc)["order_plan"]["orders"] == []


def test_valid_noninteger_share_inventory_is_not_silently_rounded():
    doc = _doc()
    original = deepcopy(doc)
    doc["book"]["positions"][1]["quantity"] = 10.125
    a = gate(doc)["gate"]
    assert a["research_risk_screen_passed"] is True
    assert a["act"] is False
    assert a["broker_execution_allowed"] is False
    assert original["book"]["positions"][1]["quantity"] == 10


def test_cash_balance_has_market_value_but_does_not_need_equity_quantity():
    doc = _doc()
    assert gate(doc)["gate"]["research_risk_screen_passed"] is True
    doc["book"]["positions"][2]["quantity"] = None
    assert gate(doc)["gate"]["research_risk_screen_passed"] is True


def test_positive_book_value_requires_shares_but_zero_value_may_hold_zero():
    doc = _doc()
    doc["book"]["positions"][1].update(quantity=0)
    assert (
        "missing_or_invalid_final_target_evidence" in gate(doc)["gate"]["reason_codes"]
    )
    doc["book"]["positions"][1].update(market_value=0, weight=0.0)
    doc["book"]["positions"][2].update(market_value=4000, weight=0.4)
    assert gate(doc)["gate"]["research_risk_screen_passed"] is True


def test_installed_rfa_gate_denies_string_share_quantity():
    doc = _doc()
    doc["book"]["positions"][0]["quantity"] = "60"
    run = subprocess.run(
        [sys.executable, "scripts/rfa-gate"],
        cwd=ROOT,
        input=json.dumps(doc),
        text=True,
        capture_output=True,
        check=True,
    )
    output = json.loads(run.stdout)
    assert output == gate(doc)
    assert output["gate"]["research_risk_screen_passed"] is False
    assert output["gate"]["broker_execution_allowed"] is False
    assert output["gate"]["act"] is False
    assert "missing_or_invalid_final_target_evidence" in output["gate"]["reason_codes"]
