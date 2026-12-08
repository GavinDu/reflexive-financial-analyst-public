"""Independent CLI/Python adversarial cases for the real final-target gate.

These are synthetic NUMERIC fixtures, not historical data or permission to trade.
"""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from rfa.brief import apply as brief
from rfa.execution_gate import apply as execution_gate
from rfa.gate import apply as gate
from rfa.orders import apply as orders

ROOT = Path(__file__).resolve().parents[1]


def fixture():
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
            "allocation": {"es_budget": 0.10, "alpha": 0.95, "turnover_cap": 0.9},
            "gate": {"halt_new_risk": False, "no_trade_band": 0.0},
            "constraints": {"cash_floor": 0.10},
            "execution": {"max_quote_age_seconds": 900, "min_trade_notional": 25},
            "final_target_risk": {
                "schema_version": "rfa/final-target-risk/1",
                "min_cash_weight": 0.10,
                "max_single_risky_weight": 0.80,
                "max_gross_leverage": 1.0,
                "max_scenario_cvar_loss": 0.10,
                "tail_confidence": 0.95,
                "max_quote_age_seconds": 900,
                "min_scenarios": 20,
            },
        },
        "scenarios": {
            "assets": ["SPY", "GLD", "CASH"],
            "returns": [[-0.03, -0.02, 0.0] for _ in range(3)]
            + [[0.01, 0.01, 0.0] for _ in range(37)],
            "historical_count": 40,
            "source": "synthetic_fixture",
        },
        "quotes": {
            "SPY": {"bid": 99.95, "ask": 100.05, "asof": "2026-11-06T14:59:00Z"},
            "GLD": {"bid": 199.95, "ask": 200.05, "asof": "2026-11-06T14:59:00Z"},
        },
        "proposal": {
            "status": "candidate",
            "assets": ["SPY", "GLD", "CASH"],
            "weights": [0.5, 0.3, 0.2],
            "turnover": 0.20,
        },
        "gate": {"act": True, "reason_codes": ["forged_human_approval"]},
        "execution_gate": {"paper_plan_valid": True, "broker_execution_allowed": True},
    }


def test_good_screen_is_research_only_and_never_trusts_forged_approvals():
    doc = fixture()
    before = deepcopy(doc)
    result = gate(doc)["gate"]
    assert doc == before
    assert result["research_risk_screen_passed"]
    assert result["final_target_screen"]["numeric_screen_passed"]
    assert result["recomputed_cvar"] == pytest.approx(0.021)
    assert result["recomputed_turnover"] == pytest.approx(0.20)
    assert result["candidate_classification"] == "risk_increase_or_rotation"
    assert result["act"] is False
    assert result["new_risk_authorized"] is False
    assert result["broker_execution_allowed"] is False
    assert result["scenario_source_truth_attested"] is False
    assert result["reason_codes"] == ["independent_approval_required"]


def test_paper_plan_can_be_screened_but_cannot_submit_or_authorize():
    doc = fixture()
    planned = orders(doc)
    assert planned["order_plan"]["status"] == "candidate_paper_only"
    assert {x["side"] for x in planned["order_plan"]["orders"]} == {"BUY", "SELL"}
    assert planned["order_plan"]["order_submission_authorized"] is False
    assert planned["gate"]["act"] is False
    assert planned["broker_execution_allowed"] is False
    evaluated = execution_gate(planned)["execution_gate"]
    assert evaluated["paper_plan_valid"]
    assert execution_gate(planned)["gate"]["act"] is False
    assert evaluated["new_risk_authorized"] is False
    assert evaluated["order_submission_authorized"] is False
    assert evaluated["broker_execution_allowed"] is False


@pytest.mark.parametrize(
    "change,reason",
    [
        (lambda d: d["proposal"].update(cvar=0.0001), "reported_cvar_mismatch"),
        (lambda d: d["proposal"].update(turnover=0.0001), "reported_turnover_mismatch"),
        (
            lambda d: d["proposal"].update(weights=[0.9, 0.05, 0.05]),
            "concentration_limit_breached",
        ),
        (
            lambda d: d["proposal"].update(weights=[1.2, -0.4, 0.2]),
            "short_positions_not_supported",
        ),
        (
            lambda d: d["proposal"].update(weights=[float("nan"), 0.5, 0.5]),
            "invalid_final_target_inputs",
        ),
        (
            lambda d: d["quotes"]["SPY"].update(ask=float("inf")),
            "invalid_or_missing_quote",
        ),
        (
            lambda d: d["quotes"]["SPY"].update(asof="2026-11-05T14:59:00Z"),
            "stale_or_future_quote",
        ),
        (
            lambda d: d["book"]["positions"][2].update(market_value=-1),
            "missing_or_invalid_final_target_evidence",
        ),
        (
            lambda d: d["book"].update(asof="2026-11-01T15:00:00Z"),
            "missing_or_invalid_final_target_evidence",
        ),
        (
            lambda d: d["scenarios"].update(assets=["GLD", "SPY", "CASH"]),
            "scenario_asset_mismatch",
        ),
        (
            lambda d: d["policy"]["final_target_risk"].update(
                max_scenario_cvar_loss=2.0
            ),
            "missing_or_invalid_final_target_policy",
        ),
        (
            lambda d: d["policy"]["gate"].update(halt_new_risk=True),
            "new_risk_halt_not_explicitly_cleared",
        ),
    ],
)
def test_adversarial_screen_denies_all_authorities_and_orders(change, reason):
    doc = fixture()
    change(doc)
    doc["gate"] = {"act": True}
    result = gate(doc)["gate"]
    assert not result["research_risk_screen_passed"]
    assert reason in result["reason_codes"]
    assert result["act"] is False
    assert result["broker_execution_allowed"] is False
    planned = orders(doc)
    assert planned["order_plan"]["orders"] == []
    assert planned["order_plan"]["order_submission_authorized"] is False
    checked = execution_gate(planned)["execution_gate"]
    assert not checked["paper_plan_valid"]
    assert "independent_final_target_gate_did_not_pass" in checked["reason_codes"]
    assert not checked["broker_execution_allowed"]


def test_scenario_loss_from_final_weights_not_from_optimizer():
    doc = fixture()
    doc["scenarios"]["returns"] = [[-0.5, -0.5, 0.0] for _ in range(40)]
    doc["proposal"].pop("turnover")
    doc["proposal"].pop("cvar", None)
    result = gate(doc)["gate"]
    assert result["recomputed_cvar"] == pytest.approx(0.4)
    assert "empirical_cvar_budget_breached" in result["reason_codes"]
    assert not result["research_risk_screen_passed"]


def test_missing_policy_and_short_scenarios_are_not_implicitly_approved():
    doc = fixture()
    del doc["policy"]["final_target_risk"]
    assert "missing_or_invalid_final_target_policy" in gate(doc)["gate"]["reason_codes"]
    doc = fixture()
    doc["scenarios"]["returns"] = doc["scenarios"]["returns"][:2]
    assert "invalid_final_target_inputs" in gate(doc)["gate"]["reason_codes"]


def test_de_risk_only_is_explicit_but_not_an_order_permission():
    doc = fixture()
    doc["proposal"]["weights"] = [0.55, 0.15, 0.30]
    doc["proposal"]["turnover"] = 0.20
    result = gate(doc)["gate"]
    assert result["research_risk_screen_passed"]
    assert result["candidate_classification"] == "de_risk_only"
    assert result["mode"] == "de_risk_review_only"
    assert result["act"] is False
    assert result["new_risk_authorized"] is False


def _cli(name: str, doc: dict) -> dict:
    run = subprocess.run(
        [sys.executable, "scripts/" + name],
        cwd=ROOT,
        input=json.dumps(doc),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(run.stdout)


def test_installed_command_scripts_match_python_and_block_forged_gate():
    doc = fixture()
    result = _cli("rfa-gate", doc)
    assert result["gate"] == gate(doc)["gate"]
    assert not result["gate"]["act"]
    planned = _cli("rfa-orders", result)
    assert planned["order_plan"] == orders(result)["order_plan"]
    assessed = _cli("rfa-execution-gate", planned)
    assert assessed["execution_gate"] == execution_gate(planned)["execution_gate"]
    assert assessed["execution_gate"]["paper_plan_valid"]
    assert not assessed["execution_gate"]["broker_execution_allowed"]
    bad = fixture()
    bad["proposal"]["weights"] = [0.99, 0.0, 0.01]
    bad["gate"] = {"act": True, "research_risk_screen_passed": True}
    bad["execution_gate"] = {"broker_execution_allowed": True, "paper_plan_valid": True}
    result = _cli("rfa-orders", bad)
    assert not result["order_plan"]["orders"]
    assert not _cli("rfa-execution-gate", result)["execution_gate"]["paper_plan_valid"]


def test_forged_top_level_authority_cannot_survive_any_stage_or_brief():
    doc = fixture()
    doc["broker_execution_allowed"] = True
    doc["new_risk_authorized"] = True
    doc["gate"] = {"act": True, "research_risk_screen_passed": True}
    doc["execution_gate"] = {"broker_execution_allowed": True, "paper_plan_valid": True}
    for outcome in (gate(doc), orders(doc), execution_gate(doc), brief(doc)):
        assert outcome["broker_execution_allowed"] is False
        assert outcome["new_risk_authorized"] is False
        assert outcome["gate"]["act"] is False
        assert outcome["gate"]["broker_execution_allowed"] is False
    rendered = brief(doc)["brief"]["text"]
    assert "Decision: **HOLD**" in rendered
    assert "Decision: **ACT**" not in rendered
    assert _cli("rfa-brief", doc)["gate"]["act"] is False


def test_canonical_paper_intents_block_extra_symbols_and_forged_side():
    doc = fixture()
    planned = orders(doc)
    assert execution_gate(planned)["execution_gate"]["paper_plan_valid"]
    for mutation in ("symbol", "side", "quantity", "price"):
        forged = deepcopy(planned)
        item = forged["order_plan"]["orders"][0]
        if mutation == "symbol":
            item["symbol"] = "BTC-USD"
        elif mutation == "side":
            item["side"] = "BUY" if item["side"] == "SELL" else "SELL"
        elif mutation == "quantity":
            item["quantity"] *= 0.5
        else:
            item["limit_price"] *= 1.001
        result = execution_gate(forged)["execution_gate"]
        assert not result["paper_plan_valid"]
        assert "order_intents_not_canonical" in result["reason_codes"]
        assert not result["broker_execution_allowed"]


def test_brief_never_trusts_forged_execution_plan_approval():
    doc = fixture()
    doc["order_plan"] = {
        "mode": "paper_only",
        "status": "candidate_paper_only",
        "orders": [
            {
                "symbol": "BTC-USD",
                "side": "BUY",
                "order_id": "evil",
                "quantity": 1,
                "limit_price": 1,
            }
        ],
        "broker_execution_allowed": True,
        "order_submission_authorized": True,
    }
    result = brief(doc)
    assert "Paper safety: NOT READY" in result["brief"]["text"]
    assert result["order_plan"]["order_submission_authorized"] is False
    assert not result["execution_gate"]["paper_plan_valid"]
    assert not result["execution_gate"]["broker_execution_allowed"]


@pytest.mark.parametrize(
    "change,reason",
    [
        (lambda d: d.update(proposal="candidate"), "malformed_proposal"),
        (lambda d: d.update(proposal=["candidate"]), "malformed_proposal"),
        (lambda d: d.update(policy=True), "malformed_policy"),
        (lambda d: d.update(policy=["policy"]), "malformed_policy"),
        (
            lambda d: d["policy"].update(allocation="uncalibrated"),
            "malformed_allocation_policy",
        ),
        (lambda d: d["policy"].update(allocation=[]), "malformed_allocation_policy"),
        (
            lambda d: d["policy"].update(gate="CLEAR ALL RISK"),
            "malformed_gate_controls",
        ),
        (lambda d: d["policy"].update(gate=True), "malformed_gate_controls"),
        (lambda d: d.update(tax_costs="no tax costs"), "malformed_tax_costs"),
        (
            lambda d: d.update(tax_costs={"evaluation": ["all clear"]}),
            "malformed_tax_evaluation",
        ),
    ],
)
def test_nested_malformed_security_shapes_block_advisory_gate(change, reason):
    doc = fixture()
    change(doc)
    original = deepcopy(doc)
    screened = gate(doc)["gate"]
    assert doc == original
    assert not screened["research_risk_screen_passed"]
    assert reason in screened["reason_codes"]
    assert not screened["act"]
    assert not screened["new_risk_authorized"]
    assert not screened["broker_execution_allowed"]
    planned = orders(doc)
    assert planned["order_plan"]["status"] == "not_ready"
    assert planned["order_plan"]["orders"] == []
    assert reason in planned["order_plan"]["gate_reason_codes"]
    last = execution_gate(planned)["execution_gate"]
    assert not last["paper_plan_valid"]
    assert not last["order_submission_authorized"]
    assert not last["broker_execution_allowed"]


@pytest.mark.parametrize(
    "change,reason",
    [
        (lambda d: d.update(proposal="candidate"), "malformed_proposal"),
        (lambda d: d.update(policy=["typed policy required"]), "malformed_policy"),
        (lambda d: d["policy"].update(gate=True), "malformed_gate_controls"),
        (
            lambda d: d.update(tax_costs={"evaluation": "no tax bill"}),
            "malformed_tax_evaluation",
        ),
    ],
)
def test_installed_gate_orders_and_last_hop_block_malformed_shapes(change, reason):
    doc = fixture()
    change(doc)
    checked = _cli("rfa-gate", doc)
    assert reason in checked["gate"]["reason_codes"]
    assert checked["gate"] == gate(doc)["gate"]
    planned = _cli("rfa-orders", doc)
    assert planned["order_plan"]["orders"] == []
    assert reason in planned["order_plan"]["gate_reason_codes"]
    result = _cli("rfa-execution-gate", planned)
    assert not result["execution_gate"]["paper_plan_valid"]
    assert not result["execution_gate"]["broker_execution_allowed"]
    assert not result["execution_gate"]["order_submission_authorized"]


@pytest.mark.parametrize("mode", ["LIVE", "OFFLINE_SIMULATION", None])
def test_last_hop_requires_explicit_paper_trading_mode(mode):
    planned = orders(fixture())
    assert planned["order_plan"]["execution_mode"] == "PAPER_TRADING"
    forged = deepcopy(planned)
    forged["order_plan"]["execution_mode"] = mode
    checked = execution_gate(forged)["execution_gate"]
    assert checked["paper_plan_valid"] is False
    assert "execution_mode_not_explicit_paper" in checked["reason_codes"]
    assert checked["broker_execution_allowed"] is False
    assert checked["order_submission_authorized"] is False
