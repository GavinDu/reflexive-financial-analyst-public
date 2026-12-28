"""Axioms: deterministic rules that outrank every statistical estimate.

Authority order is axioms > soft rules (signals, regime odds, expected returns) > candidates.
Soft evidence may only tilt or size inside the axioms' limits; it can trigger a review of an
axiom but never overrides one.

This stage does two jobs:
  1. validate the registry (schema, evidence class, promotion ledger, review dates), and
  2. check the proposal against every ACTIVE constraint axiom, independently of the stages
     that built the proposal (defence in depth: constrain enforces, axioms verify).

Limits are never duplicated here. A check reads its number from policy, so there is one
place to change a cap.
"""
from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from rfa.source_yaml import load_source_yaml
from rfa.trade_case import improvement, repairs
from rfa_core import native as _native

SCHEMA = "rfa-axioms/1"
STATUSES = ("shadow", "probation", "active", "retired")
KINDS = ("constraint", "strategy")
SEVERITIES = ("block", "warn")
EVIDENCE = ("theorem", "identity", "legal", "policy", "empirical_robust", "empirical_fragile")
DIRECT = {"theorem", "identity", "legal", "policy"}     # may be active without a ledger path
REQUIRED = ("id", "title", "kind", "evidence_class", "status", "priority", "severity",
            "mechanism", "source", "review_by")
TOL = 1e-9


# ----------------------------------------------------------------------------- loading
def load_registry(path: str | Path) -> dict[str, Any]:
    # Bounded, regular-file, duplicate-key-refusing YAML, as for other sidecars.
    value = load_source_yaml(path, context="RFA sidecar") or {}
    if not isinstance(value, dict) or not isinstance(value.get("axioms"), list):
        raise ValueError("axioms file must be a mapping with an 'axioms' list")  # noqa: TRY004
    return value


def load_ledger(path: str | Path | None) -> dict[str, Any]:
    if not path or not Path(path).exists():
        return {"config": {}, "events": []}
    value = load_source_yaml(path, context="RFA sidecar") or {}
    if not isinstance(value, dict):
        raise ValueError("axioms ledger must be a mapping")  # noqa: TRY004
    return {"config": value.get("config") or {}, "events": value.get("events") or []}


def _d(x: Any) -> date | None:
    if x is None:
        return None
    return x if isinstance(x, date) else date.fromisoformat(str(x)[:10])


# ----------------------------------------------------------------------------- validation
def _validate_ledger_path(ax: dict, events: list[dict], cfg: dict, errors: list[str]) -> None:
    aid = ax["id"]
    mine = sorted((e for e in events if e.get("id") == aid), key=lambda e: str(e.get("date")))
    if not mine:
        errors.append(f"{aid}: status '{ax['status']}' needs promotion-ledger events")
        return
    min_days = cfg.get("min_days") or {}
    prev, prev_date = None, None
    for e in mine:
        frm, to = e.get("from"), e.get("to")
        if frm != prev:
            errors.append(f"{aid}: ledger event {e.get('date')} starts from {frm!r} but state was {prev!r}")
        step = (None if prev is None else str(prev), str(to))
        if not _native.axiom_transition_allowed(*step):
            errors.append(f"{aid}: transition {prev!r} -> {to!r} is not allowed")
        if _native.axiom_is_promotion(*step):
            if not str(e.get("evidence") or "").strip():
                errors.append(f"{aid}: promotion to {to} on {e.get('date')} has no evidence")
            need = int(min_days.get(prev, 0))
            if prev_date and (_d(e.get("date")) - prev_date).days < need:
                errors.append(f"{aid}: promotion to {to} came after only "
                              f"{(_d(e.get('date')) - prev_date).days} days in {prev} (minimum {need})")
        prev, prev_date = to, _d(e.get("date"))
    if prev != ax["status"]:
        errors.append(f"{aid}: registry says '{ax['status']}' but the ledger ends at '{prev}'")


def validate(registry: dict, ledger: dict, asof: date, checks: dict[str, Any] | None = None) -> dict[str, list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    seen: set[str] = set()
    checks = checks if checks is not None else CHECKS
    cfg = ledger.get("config") or {}
    fragile_max = cfg.get("fragile_max_status", "probation")
    for ax in registry["axioms"]:
        missing = [k for k in REQUIRED if ax.get(k) in (None, "")]
        if missing:
            errors.append(f"{ax.get('id', '?')}: missing {', '.join(missing)}")
            continue
        aid = ax["id"]
        if aid in seen:
            errors.append(f"{aid}: duplicate id")
        seen.add(aid)
        if ax["kind"] not in KINDS:
            errors.append(f"{aid}: kind must be one of {KINDS}")
        if ax["evidence_class"] not in EVIDENCE:
            errors.append(f"{aid}: evidence_class must be one of {EVIDENCE}")
        if ax["status"] not in STATUSES:
            errors.append(f"{aid}: status must be one of {STATUSES}")
        if ax["severity"] not in SEVERITIES:
            errors.append(f"{aid}: severity must be one of {SEVERITIES}")
        if ax["kind"] == "strategy":
            if not ax.get("kill_condition"):
                errors.append(f"{aid}: strategy axioms need a kill_condition")
            if not ax.get("rule"):
                errors.append(f"{aid}: strategy axioms need a rule")
        check = (ax.get("check") or {}).get("name")
        if check and check not in checks:
            errors.append(f"{aid}: unknown check '{check}'")
        if ax["kind"] == "constraint" and ax["status"] == "active" and not check:
            warnings.append(f"{aid}: declared but not enforced (no check)")
        if ax["evidence_class"] == "empirical_fragile" and ax["status"] == "active":
            errors.append(f"{aid}: empirical_fragile axioms may not be above '{fragile_max}'")
        needs_path = (ax["kind"] == "strategy" or ax["evidence_class"] not in DIRECT)
        if (
            ax["status"] in ("shadow", "probation", "active", "retired")
            and needs_path
            and (ax["status"] != "retired" or any(e.get("id") == aid for e in ledger["events"]))
        ):
            _validate_ledger_path(ax, ledger["events"], cfg, errors)
        try:
            if _d(ax["review_by"]) < asof:
                warnings.append(f"{aid}: review overdue (was due {ax['review_by']})")
        except ValueError:
            errors.append(f"{aid}: review_by is not an ISO date")
    return {"errors": errors, "warnings": warnings}


def enforced(ax: dict, asof: date) -> bool:
    """Binding now: active, and for strategies not past their review date (sunset)."""
    if ax.get("status") != "active":
        return False
    return not (ax.get("kind") == "strategy" and _d(ax.get("review_by")) < asof)


# ----------------------------------------------------------------------------- checks
def _proposal(doc: dict) -> tuple[list, list] | None:
    p = doc.get("proposal") or {}
    if p.get("status") != "candidate" or not p.get("assets") or p.get("weights") is None:
        return None
    return list(p["assets"]), [float(w) for w in p["weights"]]


def _alloc(doc: dict) -> dict:
    pol = doc.get("policy") or {}
    return pol.get("allocation", pol)


def _c_sum(doc, params):
    ap = _proposal(doc)
    if ap is None:
        return None
    s = sum(ap[1])
    return (abs(s - 1.0) <= 1e-6, f"sum of weights {s:.6f}")


def _c_long_only(doc, params):
    ap = _proposal(doc)
    if ap is None:
        return None
    bad = [a for a, w in zip(*ap) if w < -1e-9]
    return (not bad, "negative weights: " + ", ".join(bad) if bad else "all weights >= 0")


def _c_cvar(doc, params):
    p, budget = doc.get("proposal") or {}, _alloc(doc).get("es_budget")
    if p.get("status") != "candidate":
        return None
    if budget is None or p.get("cvar") is None:
        return (False, "es_budget or proposal cvar missing")
    return (float(p["cvar"]) <= float(budget) + 1e-9, f"cvar {float(p['cvar']):.4f} vs budget {float(budget):.4f}")


def _c_max_weight(doc, params):
    ap = _proposal(doc)
    if ap is None:
        return None
    assets, weights = ap
    pol = doc.get("policy") or {}
    caps = dict((pol.get("constraints") or {}).get("max_weights") or {})
    wmax = _alloc(doc).get("w_max")
    # allocation.w_max is the list the allocator is given: per asset, aligned with assets
    if isinstance(wmax, list) and len(wmax) == len(assets):
        for a, m in zip(assets, wmax):
            caps.setdefault(a, m)
    bad = [f"{a} {w:.3f}>{float(caps[a]):.3f}" for a, w in zip(assets, weights)
           if caps.get(a) is not None and w > float(caps[a]) + 1e-6]
    return (not bad, "over cap: " + ", ".join(bad) if bad else "within caps")


def _c_cash_floor(doc, params):
    ap = _proposal(doc)
    floor = float(((doc.get("policy") or {}).get("constraints") or {}).get("cash_floor") or 0.0)
    if ap is None or floor <= 0:
        return None
    cash = sum(w for a, w in zip(*ap) if a == "CASH")
    return (cash >= floor - 1e-6, f"cash {cash:.3f} vs floor {floor:.3f}")


def _c_turnover(doc, params):
    p = doc.get("proposal") or {}
    pol = doc.get("policy") or {}
    cap = (pol.get("gate") or {}).get("turnover_cap", _alloc(doc).get("turnover_cap"))
    if p.get("status") != "candidate" or cap is None or p.get("turnover") is None:
        return None
    return (float(p["turnover"]) <= float(cap) + 1e-9, f"turnover {float(p['turnover']):.3f} vs cap {float(cap):.3f}")


def _c_paper(doc, params):
    x, plan = doc.get("execution_gate") or {}, doc.get("order_plan") or {}
    bad = []
    if x.get("broker_execution_allowed") is True:
        bad.append("broker_execution_allowed is true")
    if plan and plan.get("mode") != "paper_only":
        bad.append(f"order plan mode {plan.get('mode')!r}")
    return (not bad, "; ".join(bad) if bad else "paper-only")


def _evaluation(doc: dict) -> dict | None:
    """The priced trade from ``rfa-tax --mode evaluate``, or None if there isn't one."""
    tax = doc.get("tax_costs") or {}
    return tax.get("evaluation") if tax.get("evaluation_status") == "complete" else None


def _c_edge(doc, params):
    evaluation = _evaluation(doc)
    if evaluation is None:
        return None
    ratio = float(((doc.get("policy") or {}).get("gate") or {}).get("min_benefit_to_cost", 2.0))
    cost = float(evaluation["estimated_all_in_cost"])
    if cost <= TOL:
        return (True, "no cost")
    repaired = repairs(doc)
    if repaired:
        return (True, "puts right: " + ", ".join(repaired))
    try:
        benefit = improvement(doc) * float(doc["book"]["total_market_value"])
    except (KeyError, TypeError, ValueError):
        return (False, "no valid measure of what the trade improves")
    return (benefit >= ratio * cost, f"benefit {benefit:,.0f} vs {ratio:g} x cost {cost:,.0f}")


def _c_costs_priced(doc, params):
    if _proposal(doc) is None:
        return None
    priced = _evaluation(doc) is not None
    return (priced, "tax and trading cost priced" if priced else "proposal has no priced tax/cost")


def _c_tax_law(doc, params):
    law = (doc.get("tax_costs") or {}).get("law")
    raw = doc.get("asof") or (doc.get("book") or {}).get("asof")
    if not law or not raw:
        return None
    return (law.get("year") == _d(raw).year,
            f"law year {law.get('year')} for decision year {_d(raw).year}")


CHECKS: dict[str, Callable[[dict, dict], tuple[bool, str] | None]] = {
    "weights_sum_to_one": _c_sum, "long_only": _c_long_only, "cvar_within_budget": _c_cvar,
    "max_weight": _c_max_weight, "cash_floor": _c_cash_floor, "turnover_cap": _c_turnover,
    "paper_only": _c_paper, "edge_over_cost": _c_edge, "costs_priced": _c_costs_priced,
    "tax_law_current": _c_tax_law,
}


# ----------------------------------------------------------------------------- stage
def apply(doc: dict, axioms_path: str, ledger_path: str | None = None) -> dict:
    out = deepcopy(doc)
    raw = doc.get("asof") or (doc.get("book") or {}).get("asof")
    asof = _d(raw) if raw else datetime.now(UTC).date()
    registry, ledger = load_registry(axioms_path), load_ledger(ledger_path)
    report = validate(registry, ledger, asof)
    section: dict[str, Any] = {"schema": SCHEMA, "asof": asof.isoformat(),
                               "validation": report, "checked": [], "violations": [],
                               "unenforced": [], "advisory": [], "checked_checks": []}
    if report["errors"]:
        section["status"] = "invalid"
        out["axioms"] = section
        return out
    section["status"] = "ready"
    for ax in sorted(registry["axioms"], key=lambda a: (a["priority"], a["id"])):
        if not enforced(ax, asof):
            if ax["status"] in ("shadow", "probation") or (ax["kind"] == "strategy" and ax["status"] == "active"):
                section["advisory"].append({"id": ax["id"], "status": ax["status"], "kind": ax["kind"],
                                            "note": "not binding"})
            continue
        name = (ax.get("check") or {}).get("name")
        if not name:
            section["unenforced"].append(ax["id"])
            continue
        result = CHECKS[name](out, ax["check"].get("params") or {})
        if result is None:
            continue
        passed, detail = result
        section["checked"].append({"id": ax["id"], "check": name, "passed": bool(passed), "detail": detail})
        section["checked_checks"].append(name)
        if not passed:
            section["violations"].append({"id": ax["id"], "severity": ax["severity"],
                                          "priority": ax["priority"], "detail": detail,
                                          "title": ax["title"]})
    out["axioms"] = section
    return out
