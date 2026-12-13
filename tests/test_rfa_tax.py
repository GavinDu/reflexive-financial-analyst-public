import numpy as np
import pytest
import yaml

from rfa.allocate import apply as apply_allocate
from rfa.brief import apply as apply_brief
from rfa.gate import apply as apply_gate
from rfa.tax import evaluate, prepare


def _inputs(tmp_path):
    law_dir = tmp_path / "law"
    law_dir.mkdir()
    (law_dir / "2026.yaml").write_text(
        yaml.safe_dump(
            {
                "year": 2026,
                "asset_rates": {
                    "ordinary": 0.40,
                    "long_term": 0.20,
                    "gold_long_term": 0.30,
                },
                "inputs_to_confirm": [],
            }
        )
    )
    profile = tmp_path / "profile.yaml"
    profile.write_text("tax_year: 2026\nfiling_status: single\ninputs_to_confirm: []\n")
    lots = tmp_path / "lots.csv"
    lots.write_text(
        "ticker,quantity,cost_basis_per_unit,acquired_at,account,tax_character\nIAU,10,100,2020-01-01,taxable,long_term\n"
    )
    return profile, lots, law_dir


def test_prepare_blocks_missing_lots_and_evaluate_prices_sales(tmp_path):
    profile, lots, law_dir = _inputs(tmp_path)
    doc = {
        "schema": "rfa/1",
        "book": {
            "total_market_value": 100000,
            "positions": [
                {"ticker": "IAU", "weight": 0.7, "market_value": 70000},
                {"ticker": "BTC-USD", "weight": 0.3, "market_value": 30000},
            ],
        },
    }
    doc = prepare(doc, profile_path=profile, lots_path=lots, law_dir=law_dir)
    assert "BTC-USD" in doc["tax_costs"]["sell_blocked_tickers"]
    doc["proposal"] = {
        "status": "candidate",
        "assets": ["IAU", "BTC-USD"],
        "weights": [0.5, 0.5],
        "trading_cost": 0.001,
    }
    doc = evaluate(doc)
    assert doc["tax_costs"]["evaluation_status"] == "complete"
    assert doc["tax_costs"]["evaluation"]["blocked_sales"] == []
    assert doc["tax_costs"]["evaluation"]["estimated_tax"] == pytest.approx(6000.0)


def test_allocator_sell_tax_is_conditional_and_zero_pads_constraints():
    rng = np.random.default_rng(4)
    returns = rng.normal(0.0, 0.01, (100, 2))
    # CASH is the funding bucket: its price returns and expected return are
    # zero (main's final-target screen and backtest already enforce this).
    returns[:, 1] = 0.0
    doc = {
        "schema": "rfa/1",
        "book": {
            "total_market_value": 100000,
            "positions": [
                {"ticker": "IAU", "weight": 0.8},
                {"ticker": "CASH", "weight": 0.2},
            ],
        },
        "policy": {
            "allocation": {
                "es_budget": 0.005,
                "w_max": [1.0, 1.0],
                "mu": [0.0, 0.0],
                "cost": [0.0, 0.0],
            }
        },
        "strategic": {"assets": ["IAU", "CASH"]},
        "scenarios": {"assets": ["IAU", "CASH"], "returns": returns.tolist()},
        "tax_costs": {
            "asset_rates": {"IAU": 0.4, "CASH": 0.0},
            "sell_blocked_tickers": [],
        },
    }
    out = apply_allocate(doc)
    assert out["proposal"]["status"] == "candidate"
    # The tight ES budget forces a risk-driven IAU sale, which is taxed.
    assert out["proposal"]["tax_cost"] > 0
    assert (
        out["proposal"]["net_expected_return"]
        <= out["proposal"]["expected_return"] + 1e-12
    )


def test_gate_blocks_low_benefit_relative_to_all_in_cost():
    doc = {
        "schema": "rfa/1",
        "book": {"total_market_value": 100000},
        "proposal": {
            "status": "candidate",
            "cvar": 0.01,
            "turnover": 0.01,
            "net_expected_return": 0.001,
        },
        "policy": {"allocation": {"es_budget": 0.05}},
        "tax_costs": {
            "evaluation": {
                "estimated_tax": 300,
                "estimated_trading_cost": 100,
                "estimated_all_in_cost": 400,
                "blocked_sales": [],
                "risk_budget_exempt": False,
            }
        },
    }
    out = apply_gate(doc)
    assert out["gate"]["act"] is False
    assert "benefit_less_than_2x_all_in_cost" in out["gate"]["reason_codes"]
    out = apply_brief(out)
    assert "Taxes and costs" in out["brief"]["text"]
