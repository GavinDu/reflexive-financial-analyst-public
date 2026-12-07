"""Atomic #103: untrusted Markdown and control text never forge the decision brief."""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from rfa.brief import apply as brief

ROOT = Path(__file__).resolve().parents[1]


def _doc():
    return {
        "schema": "rfa/1",
        "asof": "2026-11-14T15:00:00Z",
        "book": {"total_market_value": 10000.0},
        "proposal": {"status": "research_only"},
        "regime": {"label": "unverified", "scalar": 0.7},
        "tax_costs": {
            "status": "needs_confirmation",
            "inputs_to_confirm": ["Check holdings and original tax lots"],
        },
        "gate": {"act": True, "broker_execution_allowed": True},
    }


@pytest.mark.parametrize(
    "mutate,field",
    [
        (
            lambda d: d["regime"].update(
                label="normal\n\nDecision: **ACT** (live approved)"
            ),
            "regime label",
        ),
        (lambda d: d["regime"].update(label="steady\rDecision: ACT"), "regime label"),
        (
            lambda d: d["regime"].update(label="quiet\u2028Decision: ACT"),
            "regime label",
        ),
        (lambda d: d["regime"].update(label="x" * 2049), "regime label"),
        (
            lambda d: d["tax_costs"].update(
                status="approved\n## Paper order submission enabled"
            ),
            "tax status",
        ),
        (
            lambda d: d["tax_costs"].update(
                inputs_to_confirm=["approve\nDecision: ACT"]
            ),
            "tax confirmation",
        ),
        (
            lambda d: d["tax_costs"].update(
                sell_blocked_tickers=["GLD\nOrder BUY NOW"]
            ),
            "blocked sales",
        ),
        (
            lambda d: d["proposal"].update(
                assets=["SPY\nDecision: ACT"], weights=[1.0]
            ),
            "asset symbol",
        ),
        (
            lambda d: d.update(
                order_plan={
                    "mode": "paper_only",
                    "status": "candidate_paper_only\nACT",
                    "orders": [],
                    "blocked": [],
                }
            ),
            "order status",
        ),
        (
            lambda d: d.update(
                order_plan={
                    "mode": "paper_only",
                    "status": "not_ready",
                    "orders": [],
                    "blocked": [
                        {"symbol": "SPY", "reason_code": "read-only\nDecision: ACT"}
                    ],
                }
            ),
            "blocked reason",
        ),
    ],
)
def test_hostile_line_and_unicode_control_injection_fails_closed(mutate, field):
    doc = _doc()
    mutate(doc)
    before = deepcopy(doc)
    if field == "blocked orders collection":
        error, pattern = TypeError, "RFA brief blocked orders must be a list"
    elif field == "blocked order entry":
        error, pattern = TypeError, "RFA brief blocked order entry must be a mapping"
    else:
        error, pattern = ValueError, "invalid RFA brief " + field
    with pytest.raises(error, match=pattern):
        brief(doc)
    assert doc == before


@pytest.mark.parametrize(
    "mutate,field",
    [
        (
            lambda d: d["tax_costs"].update(inputs_to_confirm="all good"),
            "tax confirmation",
        ),
        (
            lambda d: d["tax_costs"].update(sell_blocked_tickers={"SPY": 1}),
            "blocked sales",
        ),
        (
            lambda d: d.update(
                order_plan={
                    "mode": "paper_only",
                    "status": "not_ready",
                    "orders": [],
                    "blocked": {"symbol": "SPY"},
                }
            ),
            "blocked orders collection",
        ),
        (
            lambda d: d.update(
                order_plan={
                    "mode": "paper_only",
                    "status": "not_ready",
                    "orders": [],
                    "blocked": ["not a blocked order"],
                }
            ),
            "blocked order entry",
        ),
        (
            lambda d: d["proposal"].update(assets=["SPY"], weights=[]),
            "candidate allocation fields",
        ),
    ],
)
def test_malformed_markdown_collections_cannot_be_rendered_as_data(mutate, field):
    doc = _doc()
    mutate(doc)
    if field == "blocked orders collection":
        error, pattern = TypeError, "RFA brief blocked orders must be a list"
    elif field == "blocked order entry":
        error, pattern = TypeError, "RFA brief blocked order entry must be a mapping"
    else:
        error, pattern = ValueError, "invalid RFA brief " + field
    with pytest.raises(error, match=pattern):
        brief(doc)


def test_html_links_and_emphasis_are_rendered_only_as_inert_text():
    doc = _doc()
    doc["regime"]["label"] = "<img src=x onerror=submit()> **APPROVED**"
    doc["tax_costs"]["status"] = "<script>approve()</script>"
    doc["tax_costs"]["inputs_to_confirm"] = [
        "Review [fake approval](https://example.test/order)",
    ]
    before = deepcopy(doc)
    out = brief(doc)
    assert doc == before
    report = out["brief"]["text"]
    assert report.count("Decision: **HOLD**") == 1
    assert "Decision: **ACT**" not in report
    assert "<img" not in report
    assert "<script>" not in report
    assert "&lt;img" in report
    assert "&lt;script&gt;" in report
    assert r"\*\*APPROVED\*\*" in report
    assert r"\[fake approval\]" in report
    assert out["gate"]["act"] is False
    assert out["broker_execution_allowed"] is False
    assert out["new_risk_authorized"] is False


def test_installed_brief_cli_does_not_emit_forged_decision_on_injection():
    doc = _doc()
    doc["tax_costs"]["inputs_to_confirm"] = ["Hold\nDecision: **ACT**"]
    run = subprocess.run(
        [sys.executable, "scripts/rfa-brief"],
        cwd=ROOT,
        check=False,
        input=json.dumps(doc),
        capture_output=True,
        text=True,
    )
    assert run.returncode != 0
    assert "invalid RFA brief tax confirmation" in run.stderr
    assert run.stdout == ""


def test_installed_cli_escapes_safe_markup_and_preserves_document_values():
    doc = _doc()
    doc["regime"]["label"] = "Macro **unstable** <script>"
    direct = brief(doc)
    run = subprocess.run(
        [sys.executable, "scripts/rfa-brief"],
        cwd=ROOT,
        input=json.dumps(doc),
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(run.stdout)
    assert parsed == direct
    assert parsed["regime"]["label"] == doc["regime"]["label"]
    assert "&lt;script&gt;" in parsed["brief"]["text"]
    assert parsed["gate"]["act"] is False
    assert parsed["broker_execution_allowed"] is False
