import json
import subprocess
import sys
from pathlib import Path

import yaml

from rfa.book import apply as apply_book
from rfa.io import load_doc
from rfa.policy import apply as apply_policy

ROOT = Path(__file__).resolve().parents[1]


def test_book_uses_existing_portfolio_inputs(tmp_path):
    holdings = tmp_path / "holdings.csv"
    holdings.write_text(
        "ticker,quantity,cost_basis,market_value,account,notes\n"
        "SPY,10,400,,taxable,core\n"
        "CASH,,,1000,savings,cash\n"
    )
    portfolio = tmp_path / "portfolio.yaml"
    portfolio.write_text("asof: '2026-10-30'\nliabilities:\n  - balance: 500\n")
    prices = tmp_path / "prices.yaml"
    prices.write_text("SPY: 500\nCASH: 1\n")
    out = apply_book({"schema": "rfa/1"}, str(holdings), str(portfolio), str(prices))
    assert out["book"]["total_market_value"] == 6000
    assert out["book"]["positions"][0]["weight"] == 5000 / 6000
    assert out["book"]["liabilities"][0]["balance"] == 500


def test_policy_null_does_not_override(tmp_path):
    policy_file = tmp_path / "policy.yaml"
    policy_file.write_text(
        yaml.safe_dump({"allocation": {"es_budget": None, "alpha": 0.9}})
    )
    out = apply_policy(
        {"schema": "rfa/1", "policy": {"allocation": {"es_budget": 0.04}}},
        str(policy_file),
    )
    assert out["policy"]["allocation"] == {"es_budget": 0.04, "alpha": 0.9}


def test_end_to_end_json_pipe(tmp_path):
    policy = tmp_path / "policy.yaml"
    policy.write_text(
        yaml.safe_dump(
            {
                "allocation": {
                    "es_budget": 0.20,
                    "w_max": [0.8, 0.8, 0.8],
                    "mu": [0.01, 0.01, 0.0],
                    "cost": [0.0, 0.0, 0.0],
                },
            }
        )
    )
    # Scenario assets must match the synthetic book exactly; a book position
    # missing from the scenarios is never silently dropped.
    doc = {
        "schema": "rfa/1",
        "asof": "2026-10-30",
        "scenarios": {
            "assets": ["IAU", "BTC-USD", "CASH"],
            "returns": [[0.01, 0.02, 0.0], [-0.02, -0.05, 0.0], [0.01, 0.03, 0.0]],
        },
    }
    book = subprocess.run(
        [sys.executable, "scripts/rfa-book", "--holdings", "examples/portfolio/holdings.csv"],
        cwd=ROOT,
        input=json.dumps(doc),
        text=True,
        capture_output=True,
        check=True,
    )
    policy_run = subprocess.run(
        [sys.executable, "scripts/rfa-policy", "--file", str(policy)],
        cwd=ROOT,
        input=book.stdout,
        text=True,
        capture_output=True,
        check=True,
    )
    allocate = subprocess.run(
        [sys.executable, "scripts/rfa-allocate"],
        cwd=ROOT,
        input=policy_run.stdout,
        text=True,
        capture_output=True,
        check=True,
    )
    result = load_doc(allocate.stdout)
    assert result["proposal"]["status"] == "candidate"
    assert result["schema"] == "rfa/1"
    assert "book" in result and "policy" in result and "scenarios" in result


def test_complete_decision_pipeline_has_explicit_gate_and_brief():
    from rfa.allocate import apply as apply_allocate
    from rfa.brief import apply as apply_brief
    from rfa.constrain import apply as apply_constrain
    from rfa.gate import apply as apply_gate
    from rfa.regime import apply as apply_regime
    from rfa.scenarios import apply as apply_scenarios
    from rfa.strategic import apply as apply_strategic

    doc = {
        "schema": "rfa/1",
        "asof": "2026-11-01",
        "book": {
            "total_market_value": 100000,
            "positions": [
                {"ticker": "SPY", "weight": 0.70},
                {"ticker": "CASH", "weight": 0.30},
            ],
            "liabilities": [{"balance": 20000}],
        },
        "policy": {
            "allocation": {
                "es_budget": 0.20,
                "w_max": [0.80, 0.80],
                "mu": [0.01, 0.0],
                "cost": [0.0, 0.0],
            },
            "constraints": {"cash_floor": 0.20, "max_weights": {"SPY": 0.80}},
            "gate": {"no_trade_band": 0.001},
        },
        "market": {"trend": -0.7, "volatility": 0.2, "credit_stress": 0.4},
    }
    doc = apply_regime(doc)
    doc = apply_scenarios(
        doc, [[0.01, 0.0], [-0.02, 0.0], [0.005, 0.0]], ["SPY", "CASH"]
    )
    doc = apply_strategic(doc)
    doc = apply_allocate(doc)
    doc = apply_constrain(doc)
    doc = apply_gate(doc)
    doc = apply_brief(doc)

    assert doc["regime"]["label"] == "inversion"
    assert doc["scenarios"]["stress_count"] == 2
    assert doc["strategic"]["governor"] < 1.0
    assert doc["proposal"]["constraint_status"] == "passed"
    # The cash floor is now an LP bound, met to solver precision rather than
    # by repairing the weights after the solve.
    assert doc["proposal"]["weights"][1] >= 0.20 - 1e-9
    assert isinstance(doc["gate"]["act"], bool)
    assert "Decision:" in doc["brief"]["text"]
    assert doc["brief"]["reason_codes"] == doc["gate"]["reason_codes"]


def test_missing_es_budget_is_a_hold_not_an_implicit_trade():
    from rfa.gate import apply as apply_gate

    doc = {
        "schema": "rfa/1",
        "proposal": {"status": "candidate", "cvar": 0.01, "turnover": 0.01},
        "policy": {"allocation": {"es_budget": None}},
    }
    out = apply_gate(doc)
    assert out["gate"]["act"] is False
    assert "missing_es_budget" in out["gate"]["reason_codes"]
