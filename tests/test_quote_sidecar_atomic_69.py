"""Atomic #69: unambiguous quote sidecar ingress; no broker writes."""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from datetime import UTC
from io import StringIO
from pathlib import Path

import pytest

from rfa.execution_gate import apply as screen_execution
from rfa.io import MAX_RFA_INPUT_BYTES, load_doc, load_json_object
from rfa.orders import apply as apply_orders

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
            "gate": {"halt_new_risk": False},
            "final_target_risk": {
                "min_cash_weight": 0.1,
                "max_single_risky_weight": 0.8,
                "max_gross_leverage": 1.0,
                "max_scenario_cvar_loss": 0.10,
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
    }


def _quotes():
    return {
        "SPY": {"bid": 99.95, "ask": 100.05, "asof": "2026-11-06T14:59:00Z"},
        "GLD": {"bid": 199.95, "ask": 200.05, "asof": "2026-11-06T14:59:00Z"},
    }


@pytest.mark.parametrize(
    "bad,error",
    [
        ('{"SPY":{},"SPY":{"bid":100}}', "duplicate RFA JSON key"),
        ('{"SPY":{"bid":99,"bid":0}}', "duplicate RFA JSON key"),
        ('{"SPY":{"ask":99,"ask":100}}', "duplicate RFA JSON key"),
        (
            '{"SPY":{"asof":"2026-11-06T14:00:00Z","asof":"2026-11-06T15:01:00Z"}}',
            "duplicate RFA JSON key",
        ),
        ('{"SPY":{"bid":NaN}}', "non-finite RFA JSON"),
        ('{"SPY":{"ask":Infinity}}', "non-finite RFA JSON"),
        ('{"SPY":{"ask":-Infinity}}', "non-finite RFA JSON"),
        ('{"SPY":{"ask":1e999}}', "non-finite RFA JSON"),
        ('{"SPY":{"bid":}', "invalid RFA JSON"),
        ('[{"SPY":{}}]', "one JSON object"),
    ],
)
def test_strict_sidecar_helper_blocks_ambiguity(bad, error):
    error_type = TypeError if bad.startswith("[") else ValueError
    for source in (bad, StringIO(bad)):
        with pytest.raises(error_type, match=error):
            load_json_object(source)


@pytest.mark.parametrize(
    "bad,error",
    [
        ('{"SPY":{},"SPY":{"bid":100}}', "duplicate RFA JSON key"),
        ('{"SPY":{"bid":100,"bid":200}}', "duplicate RFA JSON key"),
        (
            '{"SPY":{"asof":"2026-11-06T14:59:00Z","asof":"2026-11-06T16:00:00Z"}}',
            "duplicate RFA JSON key",
        ),
        ('{"SPY":{"ask":NaN}}', "non-finite RFA JSON"),
        ('{"SPY":{"ask":Infinity}}', "non-finite RFA JSON"),
        ('{"SPY":{"ask":1e999}}', "non-finite RFA JSON"),
        ('{"SPY"', "invalid RFA JSON"),
        ("[]", "one JSON object"),
    ],
)
def test_actual_installed_orders_cli_rejects_bad_sidecars(tmp_path, bad, error):
    source = tmp_path / "quotes.json"
    source.write_text(bad, encoding="utf-8")
    run = subprocess.run(
        [sys.executable, "scripts/rfa-orders", "--quotes", str(source)],
        input=json.dumps(_doc()),
        text=True,
        capture_output=True,
        cwd=ROOT,
        check=False,
    )
    assert run.returncode != 0
    assert error in run.stderr
    assert not run.stdout.strip()


def test_actual_cli_does_not_emit_on_oversize_sidecar(tmp_path):
    source = tmp_path / "quotes.json"
    source.write_bytes(b"x" * (MAX_RFA_INPUT_BYTES + 1))
    run = subprocess.run(
        [sys.executable, "scripts/rfa-orders", "--quotes", str(source)],
        input=json.dumps(_doc()),
        text=True,
        capture_output=True,
        cwd=ROOT,
        check=False,
    )
    assert run.returncode != 0
    assert "input byte limit" in run.stderr
    assert not run.stdout.strip()


def test_actual_cli_does_not_emit_on_non_utf8_quote_file(tmp_path):
    source = tmp_path / "quotes.json"
    source.write_bytes(b'{"SPY":{"asof":"\xff"}}')
    run = subprocess.run(
        [sys.executable, "scripts/rfa-orders", "--quotes", str(source)],
        input=json.dumps(_doc()),
        text=True,
        capture_output=True,
        cwd=ROOT,
        check=False,
    )
    assert run.returncode != 0
    assert "UTF-8" in run.stderr
    assert not run.stdout.strip()


def test_valid_quote_map_cli_python_and_independent_screen_parity(tmp_path):
    source = tmp_path / "quotes.json"
    source.write_text(json.dumps(_quotes()), encoding="utf-8")
    original = _doc()
    manual = deepcopy(original)
    manual["quotes"] = deepcopy(_quotes())
    direct = apply_orders(manual)
    command = subprocess.run(
        [sys.executable, "scripts/rfa-orders", "--quotes", str(source)],
        input=json.dumps(original),
        text=True,
        capture_output=True,
        cwd=ROOT,
        check=True,
    )
    parsed = load_doc(command.stdout)
    assert parsed == direct
    assert original == _doc()
    screened = screen_execution(parsed)["execution_gate"]
    assert screened["paper_plan_valid"] is True
    assert screened["broker_execution_allowed"] is False
    assert screened["order_submission_authorized"] is False
    assert parsed["broker_execution_allowed"] is False


def test_quote_sidecar_has_no_document_schema_requirement(tmp_path):
    sidecar = tmp_path / "quotes.json"
    sidecar.write_text(json.dumps(_quotes()), encoding="utf-8")
    assert load_json_object(sidecar) == _quotes()
    with pytest.raises(ValueError, match="unsupported schema"):
        load_doc('{"schema":"rfa/8","quotes":{}}')


@pytest.mark.parametrize(
    "field,value",
    [
        ("bid", True),
        ("ask", False),
        ("bid", "199.95"),
        ("ask", "200.05"),
        ("bid", []),
        ("ask", {}),
        ("bid", None),
        ("bid", 0),
        ("ask", -2.0),
    ],
)
def test_paper_quote_numeric_type_contract_blocks_untrusted_sidecar(
    tmp_path, field, value
):
    original = _doc()
    quotes = _quotes()
    quotes["GLD"][field] = value
    manual = deepcopy(original)
    manual["quotes"] = quotes
    source_before = deepcopy(manual)
    expected = apply_orders(manual)
    assert manual == source_before
    # The independent final-target gate should reject malformed quote
    # evidence BEFORE the planner evaluates per-asset limit ladders.
    assert expected["order_plan"]["status"] == "not_ready"
    assert expected["order_plan"]["reason_code"] == (
        "independent_final_target_gate_did_not_pass"
    )
    assert expected["order_plan"]["orders"] == []
    # Exercise the quote adapter directly too: this would have returned None
    # for numeric strings/bools before the strict quote contract repair.
    from datetime import datetime

    from rfa.orders import _valid_quote

    decision = datetime(2026, 11, 6, 15, tzinfo=UTC)
    assert _valid_quote(quotes["GLD"], decision, 900, 80) == "invalid_bid_ask"
    assert expected["broker_execution_allowed"] is False
    screened = screen_execution(expected)["execution_gate"]
    assert screened["paper_plan_valid"] is False
    assert screened["new_risk_authorized"] is False
    assert screened["order_submission_authorized"] is False

    sidecar = tmp_path / "quotes.json"
    sidecar.write_text(json.dumps(quotes), encoding="utf-8")
    cli = subprocess.run(
        [sys.executable, "scripts/rfa-orders", "--quotes", str(sidecar)],
        input=json.dumps(original),
        text=True,
        capture_output=True,
        cwd=ROOT,
        check=True,
    )
    assert load_doc(cli.stdout) == expected


@pytest.mark.parametrize(
    "field,bad",
    [
        ("bid", float("nan")),
        ("ask", float("inf")),
        ("bid", float("-inf")),
    ],
)
def test_paper_quote_nonfinite_direct_research_input_never_produces_order(field, bad):
    doc = _doc()
    doc["quotes"] = _quotes()
    doc["quotes"]["GLD"][field] = bad
    outcome = apply_orders(doc)
    assert not any(
        order["symbol"] == "GLD" for order in outcome["order_plan"]["orders"]
    )
    assert outcome["order_plan"]["status"] == "not_ready"
    assert outcome["order_plan"]["reason_code"] == (
        "independent_final_target_gate_did_not_pass"
    )
    from datetime import datetime

    from rfa.orders import _valid_quote

    decision = datetime(2026, 11, 6, 15, tzinfo=UTC)
    assert _valid_quote(doc["quotes"]["GLD"], decision, 900, 80) == "invalid_quote"
    assert screen_execution(outcome)["execution_gate"]["paper_plan_valid"] is False


def test_bid_ask_valid_typed_fractional_quotes_remain_paper_model_only():
    doc = _doc()
    doc["quotes"] = _quotes()
    doc["quotes"]["GLD"]["bid"] = 199.875
    doc["quotes"]["GLD"]["ask"] = 200.125
    candidate = apply_orders(doc)
    assert any(x["symbol"] == "GLD" for x in candidate["order_plan"]["orders"])
    gate = screen_execution(candidate)["execution_gate"]
    assert gate["paper_plan_valid"] is True
    assert gate["broker_execution_allowed"] is False
    assert gate["new_risk_authorized"] is False
