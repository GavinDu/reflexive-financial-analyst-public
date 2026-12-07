"""Atomic #101: last-mile human-facing research report numeric safety."""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from rfa.brief import apply as render_brief

ROOT = Path(__file__).resolve().parents[1]


def _doc():
    return {
        "schema": "rfa/1",
        "asof": "2026-11-14T15:00:00Z",
        "regime": {"label": "synthetic", "scalar": 0.8},
        "book": {"total_market_value": 10000.0},
        "proposal": {"status": "research_only", "reason_codes": ["no_pit_source"]},
        "tax_costs": {
            "status": "needs_confirmation",
            "evaluation": {
                "estimated_tax": 100.0,
                "estimated_trading_cost": 12.0,
                "estimated_all_in_cost": 112.0,
                "blocked_sales": [],
            },
        },
        # Serialized authorizations cannot turn a static report into trading.
        "gate": {"act": True, "broker_execution_allowed": True},
    }


@pytest.mark.parametrize(
    "change,expected,error",
    [
        (lambda d: d.update(regime="ACT LIVE NOW"), "regime section", TypeError),
        (lambda d: d.update(book=["cash"]), "book section", TypeError),
        (lambda d: d.update(proposal=True), "proposal section", TypeError),
        (lambda d: d.update(tax_costs="no taxes"), "tax_costs section", TypeError),
        (lambda d: d.update(order_plan=["submit"]), "order_plan section", TypeError),
        (lambda d: d["tax_costs"].update(evaluation="no tax"), "evaluation section", TypeError),
        (lambda d: d["regime"].update(scalar=True), "percent metric", TypeError),
        (lambda d: d["regime"].update(scalar="0.8"), "percent metric", TypeError),
        (lambda d: d["regime"].update(scalar=float("nan")), "percent metric", ValueError),
        (lambda d: d["book"].update(total_market_value="10000"), "total market value", TypeError),
        (lambda d: d["book"].update(total_market_value=True), "total market value", TypeError),
        (
            lambda d: d["book"].update(total_market_value=float("inf")),
            "total market value",
            ValueError,
        ),
        (lambda d: d["book"].update(total_market_value=-1), "total market value", ValueError),
        (
            lambda d: d["tax_costs"]["evaluation"].update(estimated_tax=False),
            "estimated tax",
            TypeError,
        ),
        (
            lambda d: d["tax_costs"]["evaluation"].update(estimated_trading_cost="12"),
            "trading cost",
            TypeError,
        ),
        (
            lambda d: d["tax_costs"]["evaluation"].update(
                estimated_all_in_cost=float("nan")
            ),
            "all-in cost",
            ValueError,
        ),
    ],
)
def test_invalid_brief_sections_and_financial_fields_fail_closed(change, expected, error):
    doc = _doc()
    change(doc)
    original = deepcopy(doc)
    with pytest.raises(error, match=expected):
        render_brief(doc)
    assert doc == original


@pytest.mark.parametrize(
    "change,expected",
    [
        (
            lambda d: d.update(book={"total_market_value": "10000"}),
            "total market value",
        ),
        (lambda d: d.update(regime={"scalar": True}), "percent metric"),
        (
            lambda d: d.update(
                tax_costs={"status": "needs_confirmation", "evaluation": "approved"}
            ),
            "evaluation section",
        ),
        (lambda d: d.update(proposal=["trading"]), "proposal section"),
    ],
)
def test_installed_rfa_brief_cli_emits_no_partial_report_on_invalid_data(
    change, expected
):
    doc = _doc()
    change(doc)
    result = subprocess.run(
        [sys.executable, "scripts/rfa-brief"],
        cwd=ROOT,
        input=json.dumps(doc),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode != 0
    assert expected in result.stderr
    assert result.stdout == ""


def test_valid_report_is_nonauthorizing_and_input_unchanged():
    doc = _doc()
    original = deepcopy(doc)
    output = render_brief(doc)
    assert doc == original
    text = output["brief"]["text"]
    assert "Decision: **HOLD** (research only; no trade authorization)" in text
    assert "Book market value: **$10,000**" in text
    assert "governor 80.0%" in text
    assert "Estimated all-in cost: **$112**" in text
    assert output["gate"]["act"] is False
    assert output["gate"]["broker_execution_allowed"] is False
    assert output["broker_execution_allowed"] is False
    assert output["new_risk_authorized"] is False
    cli = subprocess.run(
        [sys.executable, "scripts/rfa-brief"],
        cwd=ROOT,
        input=json.dumps(doc),
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(cli.stdout) == output


def test_missing_optional_brief_sections_remain_research_only():
    doc = {"schema": "rfa/1", "asof": "2026-11-14T15:00:00Z"}
    report = render_brief(doc)
    assert "Decision: **HOLD**" in report["brief"]["text"]
    assert "governor n/a" in report["brief"]["text"]
    assert "Book market value: **$0**" in report["brief"]["text"]
    assert report["gate"]["broker_execution_allowed"] is False
