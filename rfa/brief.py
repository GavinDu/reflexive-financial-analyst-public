"""Render the accumulated RFA document as a concise Markdown brief."""
from __future__ import annotations
from copy import deepcopy
import math

from rfa.gate import apply as recompute_advisory_gate
from rfa.execution_gate import apply as recompute_paper_screen


def _section(doc: dict, name: str) -> dict:
    """Do not turn explicitly malformed research evidence into missing data."""
    if name not in doc:
        return {}
    value = doc[name]
    if not isinstance(value, dict):
        raise ValueError(f"invalid RFA brief {name} section")
    return value


def _number(value: object, name: str, *, nonnegative: bool = False) -> float:
    if type(value) not in (float, int):
        raise ValueError(f"invalid RFA brief {name}: strictly numeric required")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid RFA brief {name}: not representable") from exc
    if not math.isfinite(number) or (nonnegative and number < 0):
        raise ValueError(f"invalid RFA brief {name}: nonfinite or negative")
    return number


def _pct(value: object) -> str:
    if value is None:
        return "n/a"
    return f"{_number(value, 'percent metric'):.1%}"


def _money(value: object, name: str) -> float:
    if value is None:
        return 0.0
    return _number(value, name, nonnegative=True)


def apply(doc: dict) -> dict:
    if not isinstance(doc, dict):
        raise TypeError("RFA brief requires a document mapping")
    out = deepcopy(doc)
    regime = _section(doc, "regime")
    proposal = _section(doc, "proposal")
    book = _section(doc, "book")
    tax = _section(doc, "tax_costs")
    plan = _section(doc, "order_plan")
    evaluation = _section(tax, "evaluation")
    # Never render an attacker-provided gate.act as an actionable ACT.
    gate = recompute_advisory_gate(doc)["gate"]
    out["gate"] = gate
    out["broker_execution_allowed"] = False
    out["new_risk_authorized"] = False
    if doc.get("order_plan"):
        reevaluated = recompute_paper_screen(doc)
        out["execution_gate"] = reevaluated["execution_gate"]
        out["order_plan"] = reevaluated["order_plan"]
    lines = [f"# RFA brief — {doc.get('asof') or book.get('asof') or 'unknown date'}", ""]
    lines.append(f"Regime: **{regime.get('label', 'unknown')}** "
                 f"(governor {_pct(regime.get('scalar'))})")
    lines.append(f"Book market value: **${_money(book.get('total_market_value'), 'total market value'):,.0f}**")
    lines.append("")
    status = "ACT" if gate.get("act") else "HOLD"
    lines.append(f"Decision: **{status}** (research only; no trade authorization)")
    reasons = gate.get("reason_codes") or proposal.get("reason_codes") or ["no_reason_recorded"]
    lines.append("Reason codes: " + ", ".join(reasons))
    if proposal.get("weights") and proposal.get("assets"):
        lines.append("")
        lines.append("## Candidate allocation")
        for asset, weight in zip(proposal["assets"], proposal["weights"]):
            lines.append(f"- {asset}: {_pct(weight)}")
        lines.append(f"- CVaR: {_pct(proposal.get('cvar'))}")
        lines.append(f"- Turnover: {_pct(proposal.get('turnover'))}")
    if tax:
        lines.append("")
        lines.append("## Taxes and costs")
        lines.append(f"- Tax layer: **{tax.get('status', 'unknown')}**")
        if evaluation:
            lines.append(f"- Estimated tax: **${_money(evaluation.get('estimated_tax'), 'estimated tax'):,.0f}**")
            lines.append(f"- Estimated trading cost: **${_money(evaluation.get('estimated_trading_cost'), 'trading cost'):,.0f}**")
            lines.append(f"- Estimated all-in cost: **${_money(evaluation.get('estimated_all_in_cost'), 'all-in cost'):,.0f}**")
        blocked = tax.get("sell_blocked_tickers") or (evaluation.get("blocked_sales") if evaluation else []) or []
        if blocked:
            lines.append("- Sales blocked pending lots: **" + ", ".join(blocked) + "**")
        confirmations = tax.get("inputs_to_confirm") or []
        if confirmations:
            lines.append("- Inputs to confirm: **" + "; ".join(confirmations) + "**")
    # Display only independently reconstructed order intents. A malicious
    # plan may omit required display fields or impersonate a valid ladder.
    if plan:
        lines.extend(["", "## Paper-only limit-order plan",
                      f"Order status: {plan.get('status', 'unknown')}"])
        xgate = out.get("execution_gate") or {}
        if not xgate.get("paper_plan_valid"):
            lines.append("Unverified paper order intents suppressed.")
        for item in (plan.get("orders") or []) if xgate.get("paper_plan_valid") else []:
            lines.append(f"- {item['side']} {item['quantity']:g} {item['symbol']} "
                         f"limit ${item['limit_price']:,.2f} "
                         f"(window {item['window_hours']}h; {item['model']}; "
                         "fill probability not validated)")
        for item in plan.get("blocked") or []:
            lines.append(f"- BLOCKED {item['symbol']}: {item['reason_code']}")
        lines.append("Paper safety: " + (
            "PASS" if xgate.get("paper_plan_valid") else "NOT READY"))
        lines.append("No live broker orders are permitted.")
    out["brief"] = {"format": "markdown", "text": "\n".join(lines) + "\n",
                    "reason_codes": reasons}
    return out
