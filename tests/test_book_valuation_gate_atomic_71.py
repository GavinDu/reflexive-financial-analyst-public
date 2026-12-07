"""Atomic #71: complete, reconciled holdings before an advisory risk PASS."""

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
                {"ticker": "SPY", "quantity": 60, "market_value": 6000, "weight": 0.6},
                {"ticker": "GLD", "quantity": 10, "market_value": 2000, "weight": 0.2},
                {"ticker": "CASH", "market_value": 2000, "weight": 0.2},
            ],
        },
        "policy": {
            "allocation": {"es_budget": 0.1, "alpha": 0.95},
            "gate": {"halt_new_risk": False, "no_trade_band": 0.0},
            "final_target_risk": {
                "min_cash_weight": 0.1,
                "max_single_risky_weight": 0.8,
                "max_gross_leverage": 1.0,
                "max_scenario_cvar_loss": 0.1,
                "tail_confidence": 0.95,
                "max_quote_age_seconds": 900,
                "min_scenarios": 20,
            },
            "constraints": {"cash_floor": 0.1},
            "execution": {"max_quote_age_seconds": 900, "min_trade_notional": 25},
        },
        "scenarios": {
            "assets": ["SPY", "GLD", "CASH"],
            "returns": [[-0.03, -0.02, 0.0] for _ in range(3)]
            + [[0.01, 0.01, 0.0] for _ in range(37)],
        },
        "proposal": {
            "status": "candidate",
            "assets": ["SPY", "GLD", "CASH"],
            "weights": [0.5, 0.3, 0.2],
        },
        "quotes": {
            "SPY": {"bid": 99.95, "ask": 100.05, "asof": "2026-11-06T14:59:00Z"},
            "GLD": {"bid": 199.95, "ask": 200.05, "asof": "2026-11-06T14:59:00Z"},
        },
        "gate": {"act": True, "broker_execution_allowed": True},
    }


def test_reconciled_complete_book_keeps_research_only_numeric_pass():
    original = _doc()
    before = deepcopy(original)
    result = gate(original)["gate"]
    assert original == before
    assert result["research_risk_screen_passed"] is True
    assert result["act"] is False
    assert result["new_risk_authorized"] is False
    assert result["broker_execution_allowed"] is False
    plan = orders(original)
    assert plan["order_plan"]["status"] == "candidate_paper_only"
    final = execution_gate(plan)["execution_gate"]
    assert final["paper_plan_valid"] is True
    assert final["order_submission_authorized"] is False
    assert final["broker_execution_allowed"] is False


@pytest.mark.parametrize(
    "modify",
    [
        lambda x: x["book"]["positions"][0].pop("market_value"),
        lambda x: x["book"]["positions"][1].pop("market_value"),
        lambda x: x["book"]["positions"][2].pop("market_value"),
        lambda x: x["book"]["positions"][0].update(market_value=5999),
        lambda x: x["book"]["positions"][2].update(market_value=2500),
        lambda x: x["book"]["positions"][0].update(market_value=-1),
        lambda x: x["book"]["positions"][0].update(market_value=None),
        lambda x: x["book"]["positions"][0].update(market_value=True),
        lambda x: x["book"]["positions"][0].update(market_value="6000"),
        lambda x: x["book"]["positions"][0].update(market_value=float("inf")),
        lambda x: x["book"]["positions"][0].update(market_value=float("nan")),
        lambda x: x["book"]["positions"][0].update(weight=0.55),
        lambda x: x["book"].update(total_market_value=0),
        lambda x: x["book"].update(total_market_value=9000),
        lambda x: x["book"].update(positions=[]),
    ],
)
def test_partial_or_unbalanced_book_never_passes_independent_gate(modify):
    doc = _doc()
    modify(doc)
    before = deepcopy(doc)
    result = gate(doc)["gate"]
    # For NaN fixture == is not reflexive; robust no-mutation check by repr.
    assert repr(doc) == repr(before)
    assert not result["research_risk_screen_passed"]
    assert result["act"] is False
    assert result["new_risk_authorized"] is False
    assert result["broker_execution_allowed"] is False
    assert "missing_or_invalid_final_target_evidence" in result["reason_codes"]
    planned = orders(doc)
    assert planned["order_plan"]["orders"] == []
    assert planned["order_plan"]["order_submission_authorized"] is False
    final = execution_gate(planned)["execution_gate"]
    assert final["paper_plan_valid"] is False
    assert final["broker_execution_allowed"] is False
    assert "independent_final_target_gate_did_not_pass" in final["reason_codes"]


@pytest.mark.parametrize("ticker", ["SPY", "GLD", "CASH"])
def test_installed_gate_cli_rejects_single_missing_market_value(ticker):
    doc = _doc()
    next(p for p in doc["book"]["positions"] if p["ticker"] == ticker).pop(
        "market_value"
    )
    completed = subprocess.run(
        [sys.executable, "scripts/rfa-gate"],
        cwd=ROOT,
        input=json.dumps(doc),
        text=True,
        capture_output=True,
        check=True,
    )
    response = json.loads(completed.stdout)
    assert response == gate(doc)
    assert response["gate"]["research_risk_screen_passed"] is False
    assert (
        "missing_or_invalid_final_target_evidence" in response["gate"]["reason_codes"]
    )
    assert response["gate"]["broker_execution_allowed"] is False


def test_explicit_zero_cash_balance_reconciles_but_candidate_not_permitted():
    doc = _doc()
    book = doc["book"]
    book["positions"][2].update(market_value=0.0, weight=0.0)
    book["total_market_value"] = 8000
    book["positions"][0]["weight"] = 0.75
    book["positions"][1]["weight"] = 0.25
    doc["proposal"]["weights"] = [0.5, 0.3, 0.2]
    result = gate(doc)["gate"]
    # Book integrity is complete, but losing all free cash is NOT permission.
    assert result["act"] is False
    assert result["new_risk_authorized"] is False
    assert orders(doc)["order_plan"]["order_submission_authorized"] is False
