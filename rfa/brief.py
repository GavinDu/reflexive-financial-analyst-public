"""Render the accumulated RFA document as a concise Markdown brief."""
from __future__ import annotations

from copy import deepcopy


def _pct(x):
    return "n/a" if x is None else f"{float(x):.1%}"


def apply(doc: dict) -> dict:
    out = deepcopy(doc)
    regime = doc.get("regime") or {}
    proposal = doc.get("proposal") or {}
    gate = doc.get("gate") or {}
    book = doc.get("book") or {}
    lines = [f"# RFA brief — {doc.get('asof') or book.get('asof') or 'unknown date'}", ""]
    lines.append(f"Regime: **{regime.get('label', 'unknown')}** "
                 f"(governor {_pct(regime.get('scalar'))})")
    lines.append(f"Book market value: **${float(book.get('total_market_value', 0.0) or 0.0):,.0f}**")
    lines.append("")
    status = "ACT" if gate.get("act") else "HOLD"
    lines.append(f"Decision: **{status}**")
    reasons = gate.get("reason_codes") or proposal.get("reason_codes") or ["no_reason_recorded"]
    lines.append("Reason codes: " + ", ".join(reasons))
    if proposal.get("weights") and proposal.get("assets"):
        lines.append("")
        lines.append("## Candidate allocation")
        for asset, weight in zip(proposal["assets"], proposal["weights"]):
            lines.append(f"- {asset}: {_pct(weight)}")
        lines.append(f"- CVaR: {_pct(proposal.get('cvar'))}")
        lines.append(f"- Turnover: {_pct(proposal.get('turnover'))}")
    ax = doc.get("axioms") or {}
    if ax:
        n_checked = len(ax.get("checked") or [])
        lines.extend(["", "## Axioms",
                      f"Registry: **{ax.get('status')}** · {n_checked} checks run · "
                      f"{len(ax.get('violations') or [])} violations"])
        for v in ax.get("violations") or []:
            lines.append(f"- {v['severity'].upper()} {v['id']}: {v['title']} ({v['detail']})")
        if ax.get("unenforced"):
            lines.append("Declared but not enforced yet: " + ", ".join(ax["unenforced"]))
        if ax.get("advisory"):
            lines.append("Candidates (not binding): " + ", ".join(a["id"] for a in ax["advisory"]))
        for e in (ax.get("validation") or {}).get("errors", []):
            lines.append(f"- REGISTRY ERROR: {e}")
    tax = doc.get("tax") or {}
    if tax.get("status") == "ready":
        base = tax.get("baseline") or {}
        mr = tax.get("marginal_rates") or {}
        lines.extend(["", "## Taxes and costs",
                      f"Filing status: {tax.get('filing_status')} · taxable income "
                      f"${float(base.get('taxable_income') or 0):,.0f} · federal bracket "
                      f"{_pct(base.get('federal_ordinary_marginal_rate'))}",
                      "Marginal rate (federal + NIIT + NJ): "
                      f"short-term gain {_pct(mr.get('short_term_gain'))}, "
                      f"long-term gain {_pct(mr.get('long_term_gain'))}, "
                      f"collectible (gold) gain {_pct(mr.get('collectible_gain'))}, "
                      f"interest {_pct(mr.get('ordinary_interest'))}"])
        imp = tax.get("proposal_impact") or {}
        if imp.get("status") == "ready":
            lines.append(f"Proposal cost: tax ${imp['tax_total']:,.0f} + trading ${imp['txn_cost_total']:,.0f}"
                         f" vs expected benefit ${imp['expected_benefit']:,.0f}")
            if imp.get("flags"):
                lines.append("Tax flags: " + ", ".join(imp["flags"]))
        for e in tax.get("entity_scenarios") or []:
            if e.get("modelled"):
                r = e["scenarios"][-1]
                lines.append(f"Planned {e['name'] or e['type']}: ${r['net_profit']:,.0f} profit would add "
                             f"${r['added_tax']:,.0f} tax ({_pct(r['effective_rate'])})")
        if tax.get("missing_inputs"):
            lines.append("Inputs to confirm: " + "; ".join(tax["missing_inputs"][:6]))
    plan = doc.get("order_plan") or {}
    if plan:
        lines.extend(["", "## Paper-only limit-order plan",
                      f"Order status: {plan.get('status', 'unknown')}"])
        for item in plan.get("orders") or []:
            lines.append(f"- {item['side']} {item['quantity']:g} {item['symbol']} "
                         f"limit ${item['limit_price']:,.2f} "
                         f"(window {item['window_hours']}h; {item['model']}; "
                         "fill probability not validated)")
        for item in plan.get("blocked") or []:
            lines.append(f"- BLOCKED {item['symbol']}: {item['reason_code']}")
        xgate = doc.get("execution_gate") or {}
        lines.append("Paper safety: " + (
            "PASS" if xgate.get("paper_plan_valid") else "NOT READY"))
        lines.append("No live broker orders are permitted.")
    out["brief"] = {"format": "markdown", "text": "\n".join(lines) + "\n",
                    "reason_codes": reasons}
    return out
