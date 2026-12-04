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
    out["brief"] = {"format": "markdown", "text": "\n".join(lines) + "\n",
                    "reason_codes": reasons}
    return out
