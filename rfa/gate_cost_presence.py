"""Fail-closed candidate tax-cost receipt presence for research screening.

This checks required *structure*, not authenticity of the tax figures. The
final gate separately reconciles each numeric cost component and benefit.
"""

from __future__ import annotations

from typing import Any


def candidate_cost_receipt_gap(proposal: Any, tax_costs: Any) -> str | None:
    """Report missing candidate cost evaluation, without mutating its inputs.

    A configured tax/cost section without its evaluation cannot imply an
    audited zero-dollar cost. Present but invalid evaluations are rejected by
    the gate's arithmetic checker. A document with no tax/cost section at all
    keeps main's existing no-modeled-tax behaviour.
    """
    if not isinstance(proposal, dict) or proposal.get("status") != "candidate":
        return None
    if tax_costs is None or (isinstance(tax_costs, dict) and not tax_costs):
        # No tax/cost section configured: main's pipeline treats this as a
        # document without modeled taxes, as before. A malformed section, or
        # a configured one that lacks its evaluation, is a missing receipt.
        return None
    if not isinstance(tax_costs, dict) or "evaluation" not in tax_costs:
        return "missing_tax_cost_evaluation"
    return None
