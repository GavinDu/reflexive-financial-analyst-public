"""RFA document stage: ``prepare`` before allocation, ``evaluate`` before the gate.

prepare   builds per-asset buy/sell cost vectors (transaction cost plus the tax
          triggered by selling) and hold drag, and reports marginal rates.
evaluate  prices the actual proposed trades with the full tax engine, applies
          lot selection and wash-sale screening, and records whether the
          expected benefit covers the all-in cost.
"""

from __future__ import annotations

import math
from copy import deepcopy
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from . import costs as C
from .engine import TaxInputs, compute_tax, incremental_tax, marginal_rates
from .law import Law, LawError, load_law
from .lots import build_lots, plan_sale, read_lots_csv, wash_sale_flag
from .planning import entity_active, entity_scenarios

SCHEMA = "rfa-tax/1"


def _num(x: Any) -> float | None:
    if x in (None, "", "TBD", "null"):
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _asof(doc: dict) -> date:
    raw = doc.get("asof") or (doc.get("book") or {}).get("asof")
    return date.fromisoformat(str(raw)[:10]) if raw else date.today()


def _load_profile(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    value = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(value, dict):
        raise ValueError("tax profile must be a mapping")  # noqa: TRY004 - callers catch ValueError
    return value


def _positions(doc: dict) -> dict[str, dict]:
    return {
        p["ticker"]: p
        for p in (doc.get("book") or {}).get("positions", [])
        if p.get("ticker")
    }


def _mv(pos: dict | None) -> float:
    if not pos:
        return 0.0
    if pos.get("market_value") is not None:
        return float(pos["market_value"])
    if pos.get("quantity") is not None and pos.get("ticker") == "CASH":
        return float(pos["quantity"])
    return 0.0


def _active(item: dict, asof: date) -> bool:
    start, end = item.get("effective_from"), item.get("effective_to")
    return (not start or str(start) <= asof.isoformat()) and (
        not end or asof.isoformat() <= str(end)
    )


def build_base(profile: dict, law: Law, doc: dict, asof: date):
    """TaxInputs from the profile plus a list of assumptions and missing inputs."""
    assumptions: list[str] = []
    missing: list[str] = []
    status = profile.get("filing_status") or "single"
    if not profile.get("filing_status"):
        missing.append("filing_status (defaulted to single)")
    if not profile.get("filing_status_confirmed", False):
        assumptions.append(
            f"filing status '{status}' is unconfirmed; marginal rates differ materially by status"
        )
    wages = sum(
        float(w.get("annual") or 0.0)
        for w in profile.get("wages", [])
        if _active(w, asof)
    )
    if wages <= 0:
        missing.append("wages")
    p401 = _num(profile.get("pretax_401k"))
    if p401 is None:
        missing.append("pretax_401k (assumed 0)")
    cash_mv = _mv(_positions(doc).get("CASH"))
    yld = _num((profile.get("cash") or {}).get("yield_pct"))
    interest = 0.0
    if cash_mv and yld is None:
        missing.append("cash.yield_pct (savings interest not modelled)")
    elif cash_mv and yld is not None:
        interest = cash_mv * yld / 100.0
    d = profile.get("deductions") or {}
    mort, prop, other = (
        _num(d.get("mortgage_interest")),
        _num(d.get("property_tax")),
        _num(d.get("other_itemized")),
    )
    itemizing = any(v is not None for v in (mort, prop, other))
    if not itemizing:
        missing.append(
            "deductions (standard deduction assumed; mortgage interest and property tax would "
            "change your bracket if you itemize)"
        )
    njp = _num(d.get("nj_property_tax_deduction"))
    if njp is None:
        missing.append("deductions.nj_property_tax_deduction (assumed 0)")
    ytd = profile.get("ytd_realized") or {}
    carry = profile.get("carryforward") or {}
    for key, label in (
        ("short_term", "ytd_realized.short_term"),
        ("long_term", "ytd_realized.long_term"),
        ("collectible", "ytd_realized.collectible"),
    ):
        if _num(ytd.get(key)) is None:
            missing.append(f"{label} (assumed 0)")
    for key in ("short_term", "long_term"):
        if _num(carry.get(key)) is None:
            missing.append(f"carryforward.{key} (assumed 0)")
    biz = 0.0
    sstb, w2w, ubia = True, 0.0, 0.0
    for e in profile.get("entities", []) or []:
        if entity_active(e, asof):
            biz += float(e.get("annual_net_profit") or 0.0)
            sstb = True if e.get("sstb") is None else bool(e["sstb"])
            w2w, ubia = float(e.get("w2_wages") or 0.0), float(e.get("ubia") or 0.0)
    if law.fallback:
        assumptions.append(f"no law file for {law.requested_year}; using {law.year}")
    if law.nj["schedule_status"] == "assumed":
        assumptions.append(
            f"NJ {law.requested_year} rate schedule assumed equal to {law.nj['schedule_year']}"
        )
    base = TaxInputs(
        filing_status=law.check_status(status),
        wages=wages,
        pretax_401k=p401 or 0.0,
        interest_taxable=interest,
        st_gain=_num(ytd.get("short_term")) or 0.0,
        lt_gain=_num(ytd.get("long_term")) or 0.0,
        lt_collectible=_num(ytd.get("collectible")) or 0.0,
        carry_st=_num(carry.get("short_term")) or 0.0,
        carry_lt=_num(carry.get("long_term")) or 0.0,
        business_profit=biz,
        business_sstb=sstb,
        business_w2_wages=w2w,
        business_ubia=ubia,
        itemized_mortgage_interest=mort or 0.0,
        itemized_property_tax=prop or 0.0,
        itemized_other=other or 0.0,
        itemizing_inputs_given=itemizing,
        nj_property_tax_deduction=njp or 0.0,
    )
    return base, assumptions, missing


def _context(
    doc: dict, profile_path: str | None, lots_path: str | None, law_dir: str | None
):
    profile = _load_profile(profile_path)
    asof = _asof(doc)
    law = load_law(asof.year, law_dir)
    base, assumptions, missing = build_base(profile, law, doc, asof)
    positions = _positions(doc)
    lots = build_lots(
        list(positions.values()), read_lots_csv(lots_path) if lots_path else []
    )
    rates = marginal_rates(base, law)
    return profile, asof, law, base, assumptions, missing, positions, lots, rates


def _gain_fields(character: str, short: float, long: float) -> dict[str, float]:
    long_field = "lt_collectible" if character == "collectible" else "lt_gain"
    return {"st_gain": short, long_field: long}


def _rates_for_lots(rates: dict, character: str) -> dict[str, float]:
    return {
        "short": rates["short_term_gain"]["total"],
        "long": rates[C.LT_KIND.get(character, "long_term_gain")]["total"],
    }


def _assets(doc: dict) -> list[str]:
    return list(
        (doc.get("strategic") or {}).get("assets")
        or (doc.get("scenarios") or {}).get("assets")
        or [
            p["ticker"]
            for p in (doc.get("book") or {}).get("positions", [])
            if p.get("ticker")
        ]
    )


def _law_status(law: Law) -> dict[str, Any]:
    return {
        "year": law.year,
        "requested_year": law.requested_year,
        "fallback": law.fallback,
        "verified_on": str(law.d.get("verified_on")),
        "unverified_items": [p["item"] for p in law.unverified_items()],
    }


def prepare(
    doc: dict,
    profile_path: str | None = None,
    lots_path: str | None = None,
    law_dir: str | None = None,
) -> dict:
    out = deepcopy(doc)
    try:
        profile, asof, law, base, assumptions, missing, positions, lots, rates = (
            _context(doc, profile_path, lots_path, law_dir)
        )
    except (LawError, ValueError) as exc:
        out["tax"] = {"schema": SCHEMA, "status": "not_ready", "reason_code": str(exc)}
        return out
    overrides = profile.get("assets") or {}
    method = profile.get("lot_method", "min_tax")
    assets = _assets(doc)
    cost_buy, cost_sell, drag, per_asset = [], [], [], {}
    for a in assets:
        info = C.asset_info(a, overrides)
        txn = C.txn_cost_fraction(info)
        pos = positions.get(a)
        mv = _mv(pos)
        tax_frac, notes = 0.0, []
        if a != "CASH" and mv > 0:
            if a not in lots:
                notes.append("no_lots")
            else:
                sale = plan_sale(
                    lots[a], mv, asof, _rates_for_lots(rates, info["character"]), method
                )
                inc = incremental_tax(
                    base,
                    _gain_fields(
                        info["character"], sale["short_gain"], sale["long_gain"]
                    ),
                    law,
                )
                tax_frac = max(0.0, inc["total"]) / mv
                if sale["basis_unknown"]:
                    notes.append("basis_unknown_worst_case")
                if sale["date_unknown"]:
                    notes.append("acquired_date_unknown_assumed_short_term")
        if not info["known_ticker"]:
            notes.append("ticker_class_assumed_equity_etf")
        d = C.hold_drag_annual(info, {k: v["total"] for k, v in rates.items()})
        for k, v in d.items():
            if v is None and a != "CASH":
                missing.append(f"{a}.{k} unknown (counted as 0 in hold drag)")
        cost_buy.append(txn)
        cost_sell.append(txn + tax_frac)
        drag.append((d["expense_ratio"] or 0.0) + (d["distribution_tax"] or 0.0))
        per_asset[a] = {
            "class": info["class"],
            "character": info["character"],
            "txn_cost": txn,
            "sell_tax_per_dollar": tax_frac,
            "notes": notes,
            "hold_drag_annual": drag[-1],
        }
        if "basis_unknown_worst_case" in notes:
            missing.append(f"{a}: cost basis (worst case = zero basis used)")
        if "acquired_date_unknown_assumed_short_term" in notes:
            missing.append(f"{a}: acquisition date (assumed short-term)")
    baseline = compute_tax(base, law)
    sensitivity = {}
    if not profile.get("filing_status_confirmed", False):
        alt = "mfj" if base.filing_status == "single" else "single"
        alt_rates = marginal_rates(
            TaxInputs(**{**base.__dict__, "filing_status": alt}), law
        )
        sensitivity["filing_status_alt"] = {
            "status": alt,
            "assumes_same_total_household_income": True,
            "marginal_rates": {k: v["total"] for k, v in alt_rates.items()},
        }
    entities = [
        entity_scenarios(base, law, e)
        for e in profile.get("entities", []) or []
        if not entity_active(e, asof)
    ]
    out["tax"] = {
        "schema": SCHEMA,
        "status": "ready",
        "asof": asof.isoformat(),
        "jurisdiction": {
            "state": (profile.get("residence") or {}).get("state"),
            "zip": (profile.get("residence") or {}).get("zip"),
        },
        "filing_status": base.filing_status,
        "law": _law_status(law),
        "baseline": {
            "wages": base.wages,
            "taxable_income": baseline["taxable_income"],
            "deduction_type": baseline["deduction_type"],
            "federal_income_tax": baseline["federal_income_tax"],
            "nj_tax": baseline["nj_tax"],
            "additional_medicare": baseline["additional_medicare"],
            "niit": baseline["niit"],
            "federal_ordinary_marginal_rate": baseline[
                "federal_ordinary_marginal_rate"
            ],
        },
        "marginal_rates": {k: v["total"] for k, v in rates.items()},
        "marginal_rate_components": rates,
        "per_asset": per_asset,
        "cost_vectors": {
            "assets": assets,
            "cost_buy": cost_buy,
            "cost_sell": cost_sell,
            "hold_drag_annual": drag,
        },
        "entity_scenarios": entities,
        "sensitivity": sensitivity,
        "assumptions": assumptions,
        "missing_inputs": sorted(set(missing)),
        "lot_method": method,
    }
    return out


def _portfolio_cvar(returns: np.ndarray, w: np.ndarray, alpha: float) -> float:
    losses = np.sort(-(returns @ w))[::-1]
    k = max(1, math.ceil((1 - alpha) * len(losses)))
    return float(losses[:k].mean())


def evaluate(
    doc: dict,
    profile_path: str | None = None,
    lots_path: str | None = None,
    law_dir: str | None = None,
) -> dict:
    out = deepcopy(doc)
    tax = deepcopy(doc.get("tax") or {})
    proposal = doc.get("proposal") or {}
    if proposal.get("status") != "candidate" or not proposal.get("assets"):
        tax["proposal_impact"] = {
            "status": "not_ready",
            "reason_code": "no_candidate_proposal",
        }
        out["tax"] = tax
        return out
    try:
        profile, asof, law, base, _assumptions, missing, positions, lots, rates = (
            _context(doc, profile_path, lots_path, law_dir)
        )
    except (LawError, ValueError) as exc:
        tax["proposal_impact"] = {"status": "not_ready", "reason_code": str(exc)}
        out["tax"] = tax
        return out
    overrides = profile.get("assets") or {}
    method = profile.get("lot_method", "min_tax")
    book = doc.get("book") or {}
    total = float(book.get("total_market_value") or 0.0)
    assets, w_new = proposal["assets"], np.array(proposal["weights"], dtype=float)
    w_prev = np.array(
        [float((positions.get(a) or {}).get("weight") or 0.0) for a in assets]
    )
    if w_prev.sum() > 0:
        w_prev = w_prev / w_prev.sum()  # same normalisation the allocator uses
    delta = (w_new - w_prev) * total
    short = long_g = long_c = 0.0
    txn_total, sell_notional, buy_notional = 0.0, 0.0, 0.0
    rows, flags = [], set()
    for a, d in zip(assets, delta):
        info = C.asset_info(a, overrides)
        txn = abs(d) * C.txn_cost_fraction(info)
        txn_total += txn
        row = {"ticker": a, "trade_usd": float(d), "txn_cost": txn}
        if d > 0:
            buy_notional += d
        elif d < 0 and a != "CASH":
            sell_notional += -d
            if a not in lots:
                row["notes"] = ["no_lots_tax_not_computed"]
                flags.add("no_lots_tax_not_computed")
            else:
                sale = plan_sale(
                    lots[a], -d, asof, _rates_for_lots(rates, info["character"]), method
                )
                s, l = sale["short_gain"], sale["long_gain"]
                loss = s + l
                if wash_sale_flag(
                    a,
                    loss,
                    asof,
                    profile.get("recent_purchases") or [],
                    info["wash_sale"],
                ):
                    flags.add("wash_sale_loss_disallowed")
                    s = max(0.0, s)
                    l = max(0.0, l)
                row.update(
                    {
                        "realized_short": s,
                        "realized_long": l,
                        "lots": sale["lots"],
                        "character": info["character"],
                    }
                )
                if info["character"] == "collectible":
                    long_c += l
                else:
                    long_g += l
                short += s
                if sale["basis_unknown"]:
                    flags.add("tax_basis_unknown_worst_case")
                if sale["date_unknown"]:
                    flags.add("acquired_date_unknown_assumed_short_term")
                if sale["shortfall"] > 1e-6:
                    flags.add("sale_exceeds_lot_value")
        rows.append(row)
    inc = incremental_tax(
        base, {"st_gain": short, "lt_gain": long_g, "lt_collectible": long_c}, law
    )
    tax_total = inc["total"]
    total_cost = tax_total + txn_total
    mu = (doc.get("strategic") or {}).get("mu") or [0.0] * len(assets)
    expected_benefit = float(np.dot(np.array(mu, dtype=float), w_new - w_prev))
    risk_driven, cvar_now = False, None
    scen = doc.get("scenarios") or {}
    budget = (
        (doc.get("policy") or {}).get("allocation") or doc.get("policy") or {}
    ).get("es_budget")
    if (
        scen.get("returns") is not None
        and scen.get("assets") == assets
        and budget is not None
    ):
        alpha = float(
            ((doc.get("policy") or {}).get("allocation") or {}).get("alpha", 0.95)
        )
        cvar_now = _portfolio_cvar(
            np.asarray(scen["returns"], dtype=float), w_prev, alpha
        )
        risk_driven = cvar_now > float(budget) + 1e-9
    tax["proposal_impact"] = {
        "status": "ready",
        "trades": rows,
        "sell_notional": sell_notional,
        "buy_notional": buy_notional,
        "realized": {
            "short_term": short,
            "long_term": long_g,
            "long_term_collectible": long_c,
        },
        "tax_by_component": {k: v for k, v in inc.items() if k != "total"},
        "tax_total": tax_total,
        "txn_cost_total": txn_total,
        "total_cost": total_cost,
        "expected_benefit": expected_benefit,
        "benefit_to_cost": (expected_benefit / total_cost)
        if total_cost > 1e-9
        else None,
        "current_cvar": cvar_now,
        "risk_driven": risk_driven,
        "flags": sorted(flags),
        "lot_method": method,
    }
    tax["missing_inputs"] = sorted(set(tax.get("missing_inputs", [])) | set(missing))
    out["tax"] = tax
    return out
