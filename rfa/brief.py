"""Render the accumulated RFA document as a concise Markdown brief."""
from __future__ import annotations
from copy import deepcopy

from rfa.gate import apply as recompute_advisory_gate
from rfa.execution_gate import apply as recompute_paper_screen

def _pct(x):
    return "n/a" if x is None else f"{float(x):.1%}"

def apply(doc: dict) -> dict:
    out = deepcopy(doc)
    regime = doc.get("regime") or {}
    proposal = doc.get("proposal") or {}
    # Never render an attacker-provided gate.act as an actionable ACT.
    gate = recompute_advisory_gate(doc)["gate"]
    out["gate"] = gate
    out["broker_execution_allowed"] = False
    out["new_risk_authorized"] = False
    if doc.get("order_plan"):
        reevaluated = recompute_paper_screen(doc)
        out["execution_gate"] = reevaluated["execution_gate"]
        out["order_plan"] = reevaluated["order_plan"]
    book = doc.get("book") or {}
    tax = doc.get("tax_costs") or {}
    lines = [f"# RFA brief — {doc.get('asof') or book.get('asof') or 'unknown date'}", ""]
    lines.append(f"Regime: **{regime.get('label', 'unknown')}** "
                 f"(governor {_pct(regime.get('scalar'))})")
    lines.append(f"Book market value: **${float(book.get('total_market_value', 0.0) or 0.0):,.0f}**")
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
        evaluation = tax.get("evaluation") or {}
        if evaluation:
            lines.append(f"- Estimated tax: **${float(evaluation.get('estimated_tax') or 0.0):,.0f}**")
            lines.append(f"- Estimated trading cost: **${float(evaluation.get('estimated_trading_cost') or 0.0):,.0f}**")
            lines.append(f"- Estimated all-in cost: **${float(evaluation.get('estimated_all_in_cost') or 0.0):,.0f}**")
        blocked = tax.get("sell_blocked_tickers") or (evaluation.get("blocked_sales") if evaluation else []) or []
        if blocked:
            lines.append("- Sales blocked pending lots: **" + ", ".join(blocked) + "**")
        confirmations = tax.get("inputs_to_confirm") or []
        if confirmations:
            lines.append("- Inputs to confirm: **" + "; ".join(confirmations) + "**")
    # Display only independently reconstructed order intents. A malicious
    # plan may omit required display fields or impersonate a valid ladder.
    plan = out.get("order_plan") or {}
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
