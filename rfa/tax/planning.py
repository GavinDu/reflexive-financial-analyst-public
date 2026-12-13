"""Entity planning: what a planned services business would add to the tax bill.

Only a single-member LLC or sole proprietorship (Schedule C) is modelled. Other
structures are reported as ``not_modelled`` with the verified facts we do have
(for example NJ BAIT eligibility) instead of guessing numbers.
"""

from __future__ import annotations

from typing import Any

from .engine import TaxInputs, compute_tax, incremental_tax
from .law import Law

MODELLED = {"single_member_llc", "sole_proprietorship"}
DEFAULT_LEVELS = [25000.0, 50000.0, 100000.0]


def entity_active(entity: dict[str, Any], asof) -> bool:
    if (entity.get("status") or "planned") != "active":
        return False
    start = entity.get("start")
    return start is None or str(start) <= asof.isoformat()


def entity_scenarios(
    base: TaxInputs, law: Law, entity: dict[str, Any]
) -> dict[str, Any]:
    etype = entity.get("type") or "single_member_llc"
    out: dict[str, Any] = {
        "name": entity.get("name"),
        "type": etype,
        "status": entity.get("status") or "planned",
    }
    bait = law.nj["bait"]
    if etype not in MODELLED:
        out["modelled"] = False
        out["note"] = (
            f"{etype} is not modelled; add the rules to law data before relying on it. "
            f"NJ BAIT-eligible types: {', '.join(bait['eligible'])}."
        )
        return out
    sstb = entity.get("sstb")
    levels = entity.get("projected_net_profit_levels") or DEFAULT_LEVELS
    inp = base.plus()
    inp = TaxInputs(
        **{
            **inp.__dict__,
            "business_sstb": True if sstb is None else bool(sstb),
            "business_w2_wages": float(entity.get("w2_wages") or 0.0),
            "business_ubia": float(entity.get("ubia") or 0.0),
        }
    )
    rows = []
    before = compute_tax(inp, law)
    for p in levels:
        inc = incremental_tax(inp, {"business_profit": p}, law)
        after = compute_tax(inp.plus(business_profit=p), law)
        rows.append(
            {
                "net_profit": p,
                "added_tax": inc["total"],
                "effective_rate": inc["total"] / p if p else None,
                "components": {k: v for k, v in inc.items() if k != "total"},
                "qbi_deduction": after["qbi_deduction"] - before["qbi_deduction"],
                "after_tax_profit": p - inc["total"],
            }
        )
    out.update(
        {
            "modelled": True,
            "levels_are_illustrative": not entity.get("projected_net_profit_levels"),
            "sstb_assumed": sstb is None,
            "scenarios": rows,
            "notes": [
                "W-2 wages already exceed the Social Security wage base, so LLC profit adds only "
                "the 2.9% Medicare portion of self-employment tax plus the 0.9% Additional Medicare tax."
                if inp.wages > law.fed["social_security"]["wage_base"]
                else "Social Security portion of self-employment tax applies up to the wage base.",
                "NJ taxes net business profit at ordinary rates and does not follow the federal QBI deduction.",
                f"NJ BAIT is not available to a {etype} ({', '.join(bait['not_eligible'])}).",
                "S-corporation salary/distribution planning is not modelled.",
            ],
        }
    )
    return out
