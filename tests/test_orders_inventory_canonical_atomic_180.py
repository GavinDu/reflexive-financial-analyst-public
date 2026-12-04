"""#180: direct paper order planner must not create inventory from coerced data."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from rfa import orders as order_module

ROOT = Path(__file__).resolve().parents[1]


def _doc():
    return {
        "schema": "rfa/1", "asof": "2026-11-06T15:00:00Z",
        "book": {
            "asof": "2026-11-06T14:55:00Z",
            "total_market_value": 10000.0,
            "positions": [
                {"ticker": "SPY", "quantity": 60., "market_value": 6000., "weight": .6},
                {"ticker": "GLD", "quantity": 10., "market_value": 2000., "weight": .2},
                {"ticker": "CASH", "market_value": 2000., "weight": .2},
            ],
        },
        "policy": {
            "allocation": {"es_budget": .10, "alpha": .95},
            "gate": {"halt_new_risk": False},
            "final_target_risk": {
                "min_cash_weight": .10,
                "max_single_risky_weight": .8,
                "max_gross_leverage": 1.,
                "max_scenario_cvar_loss": .10,
                "tail_confidence": .95,
                "max_quote_age_seconds": 900,
                "min_scenarios": 20,
            },
            "constraints": {"cash_floor": .10},
            "execution": {"max_quote_age_seconds": 900, "min_trade_notional": 25},
        },
        "scenarios": {"assets": ["SPY", "GLD", "CASH"],
                      "returns": [[-.03, -.02, 0.] for _ in range(3)]
                                 + [[.01, .01, 0.] for _ in range(37)]},
        "proposal": {"status": "candidate",
                     "assets": ["SPY", "GLD", "CASH"],
                     "weights": [.5, .3, .2]},
        "quotes": {
            "SPY": {"bid": 99.95, "ask": 100.05,
                    "asof": "2026-11-06T14:59:00Z"},
            "GLD": {"bid": 199.95, "ask": 200.05,
                    "asof": "2026-11-06T14:59:00Z"},
        },
    }


def _optimistic_gate(monkeypatch):
    # Model a failure in the upstream advisory gate. The independent
    # planner must still refuse malformed custody/targets.
    monkeypatch.setattr(
        order_module, "recompute_advisory_gate",
        lambda doc: {"gate": {
            "research_risk_screen_passed": True,
            "reason_codes": [],
            "act": False, "broker_execution_allowed": False,
            "new_risk_authorized": False,
        }},
    )


def test_valid_direct_planner_preserves_paper_only_model_with_spoofed_gate(monkeypatch):
    _optimistic_gate(monkeypatch)
    original = _doc()
    prior = deepcopy(original)
    out = order_module.apply(original)
    assert original == prior
    assert out["order_plan"]["status"] == "candidate_paper_only"
    assert out["order_plan"]["orders"]
    assert out["broker_execution_allowed"] is False
    assert out["order_plan"]["order_submission_authorized"] is False


@pytest.mark.parametrize("mutation", [
    lambda d: d["book"].update(total_market_value="10000"),
    lambda d: d["book"].update(total_market_value=True),
    lambda d: d["book"].update(total_market_value=float("inf")),
    lambda d: d["book"].update(total_market_value=10050),
    lambda d: d["book"]["positions"].append(
        {"ticker": "SPY", "market_value": 10, "quantity": 1}),
    lambda d: d["book"]["positions"][2].update(market_value=True),
    lambda d: d["book"]["positions"][2].update(market_value="2000"),
    lambda d: d["book"]["positions"][0].update(market_value=float("nan")),
    lambda d: d["book"]["positions"][0].update(quantity="60"),
    lambda d: d["book"]["positions"].append("not-a-position"),
    lambda d: d["book"]["positions"][0].update(ticker=""),
    lambda d: d["book"]["positions"].pop(),
    lambda d: d["proposal"].update(weights=[".5", .3, .2]),
    lambda d: d["proposal"].update(weights=[True, .3, .2]),
    lambda d: d["proposal"].update(weights=[.8, .3, .2]),
    lambda d: d["proposal"].update(assets=["SPY", "SPY", "CASH"]),
    lambda d: d["proposal"].update(assets=["SPY", "GLD", "BTC-USD"]),
])
def test_malformed_owned_inventory_or_targets_never_create_plan(monkeypatch, mutation):
    _optimistic_gate(monkeypatch)
    doc = _doc()
    mutation(doc)
    out = order_module.apply(doc)
    assert out["order_plan"]["status"] == "not_ready"
    assert out["order_plan"]["orders"] == []
    assert out["order_plan"]["reason_code"] == (
        "invalid_or_unreconciled_portfolio_snapshot")
    assert out["order_plan"]["broker_execution_allowed"] is False
    assert out["order_plan"]["order_submission_authorized"] is False
    assert out["broker_execution_allowed"] is False


def test_real_cli_and_direct_api_valid_parity_and_no_broker_authority():
    doc = _doc()
    direct = order_module.apply(doc)
    cli = subprocess.run(
        [sys.executable, "scripts/rfa-orders"],
        cwd=ROOT, input=json.dumps(doc), text=True, capture_output=True,
        check=True, timeout=15,
    )
    assert json.loads(cli.stdout) == direct
    assert direct["order_plan"]["status"] == "candidate_paper_only"
    assert direct["broker_execution_allowed"] is False
