"""Axioms layer: registry validation, promotion ledger, proposal checks, gate authority."""
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest
import yaml

from rfa import axioms, gate
from rfa.tax import evaluate, prepare

ROOT = Path(__file__).resolve().parents[1]
REG = str(ROOT / "data/axioms/axioms.yaml")
LED = str(ROOT / "data/axioms/ledger.yaml")
ASOF = date(2026, 11, 10)


def ax(**kw):
    base = {"id": "X", "title": "t", "kind": "constraint", "evidence_class": "policy", "status": "active",
            "priority": 5, "severity": "block", "mechanism": "m", "source": "s", "review_by": "2027-01-01",
            "check": {"name": "long_only"}}
    base.update(kw)
    return base


def val(axs, events=None, cfg=None):
    return axioms.validate({"axioms": axs}, {"config": cfg or {"min_days": {"shadow": 90, "probation": 90}},
                                             "events": events or []}, ASOF)


def ev(i, d, frm, to, evidence="pre-registered test"):
    return {"id": i, "date": d, "from": frm, "to": to, "evidence": evidence}


# ---------- registry ----------
def test_seed_registry_is_valid_and_honest_about_gaps():
    r = axioms.validate(axioms.load_registry(REG), axioms.load_ledger(LED), ASOF)
    assert r["errors"] == []
    assert any("A-NO-ARBITRAGE" in w for w in r["warnings"])        # declared, not yet enforced


def test_missing_fields_duplicates_and_unknown_check():
    r = val([ax(id="A"), ax(id="A"), {"id": "B"}, ax(id="C", check={"name": "nope"})])
    text = " | ".join(r["errors"])
    assert "duplicate id" in text and "B: missing" in text and "unknown check 'nope'" in text


def test_strategy_needs_kill_condition_and_rule():
    r = val([ax(id="S", kind="strategy", status="shadow")], [ev("S", "2026-01-01", None, "shadow")])
    assert any("kill_condition" in e for e in r["errors"]) and any("need a rule" in e for e in r["errors"])


def test_empirical_axiom_cannot_be_active_without_ledger_path():
    r = val([ax(id="E", evidence_class="empirical_robust", status="active")])
    assert any("needs promotion-ledger events" in e for e in r["errors"])


def test_promotion_path_rules():
    s = {"kind": "strategy", "rule": "r", "kill_condition": "k", "evidence_class": "empirical_robust"}
    good = [ev("S", "2026-01-01", None, "shadow"), ev("S", "2026-04-15", "shadow", "probation"),
            ev("S", "2026-08-01", "probation", "active")]
    assert val([ax(id="S", status="active", **s)], good)["errors"] == []
    skip = [ev("S", "2026-01-01", None, "shadow"), ev("S", "2026-06-01", "shadow", "active")]
    assert any("not allowed" in e for e in val([ax(id="S", status="active", **s)], skip)["errors"])
    fast = [ev("S", "2026-01-01", None, "shadow"), ev("S", "2026-01-20", "shadow", "probation")]
    assert any("after only 19 days" in e for e in val([ax(id="S", status="probation", **s)], fast)["errors"])
    noev = [ev("S", "2026-01-01", None, "shadow"), ev("S", "2026-06-01", "shadow", "probation", evidence=" ")]
    assert any("no evidence" in e for e in val([ax(id="S", status="probation", **s)], noev)["errors"])
    mismatch = [ev("S", "2026-01-01", None, "shadow")]
    assert any("ledger ends at 'shadow'" in e for e in val([ax(id="S", status="probation", **s)], mismatch)["errors"])


def test_fragile_cannot_be_active_and_demotion_is_allowed():
    s = {"kind": "strategy", "rule": "r", "kill_condition": "k"}
    path = [ev("F", "2026-01-01", None, "shadow"), ev("F", "2026-05-01", "shadow", "probation"),
            ev("F", "2026-09-01", "probation", "active")]
    r = val([ax(id="F", evidence_class="empirical_fragile", status="active", **s)], path)
    assert any("empirical_fragile" in e for e in r["errors"])
    demoted = path + [ev("F", "2026-10-01", "active", "shadow")]
    assert val([ax(id="F", evidence_class="empirical_robust", status="shadow", **s)], demoted)["errors"] == []


# ---------- sunset ----------
def test_strategy_axiom_past_review_stops_binding_but_constraint_keeps_binding():
    strat = ax(id="S", kind="strategy", status="active", review_by="2026-01-01")
    cons = ax(id="C", review_by="2026-01-01")
    assert not axioms.enforced(strat, ASOF) and axioms.enforced(cons, ASOF)


# ---------- proposal checks ----------
def doc(weights=(0.5, 0.5), **over):
    d = {"asof": "2026-11-10",
         "policy": {"allocation": {"es_budget": 0.05, "w_max": [0.6, 1.0]},
                    "constraints": {"cash_floor": 0.2}, "gate": {"turnover_cap": 0.5}},
         "proposal": {"status": "candidate", "assets": ["IAU", "CASH"], "weights": list(weights),
                      "cvar": 0.03, "turnover": 0.1}}
    d.update(over)
    return d


def run(d, tmp_path, registry=None):
    path = tmp_path / "a.yaml"
    path.write_text(yaml.safe_dump(registry or {"axioms": [
        ax(id="A1", check={"name": "weights_sum_to_one"}, priority=10),
        ax(id="A2", check={"name": "long_only"}),
        ax(id="A3", check={"name": "cvar_within_budget"}, priority=1),
        ax(id="A4", check={"name": "max_weight"}),
        ax(id="A5", check={"name": "cash_floor"}),
        ax(id="A6", check={"name": "turnover_cap"}),
        ax(id="A7", check={"name": "paper_only"}, priority=0)]}))
    return axioms.apply(d, str(path), None)["axioms"]


def ids(section):
    return [v["id"] for v in section["violations"]]


def test_clean_proposal_passes_every_check(tmp_path):
    s = run(doc(), tmp_path)
    assert s["status"] == "ready" and s["violations"] == []
    assert {c["check"] for c in s["checked"]} == {"weights_sum_to_one", "long_only", "cvar_within_budget",
                                                  "max_weight", "cash_floor", "turnover_cap", "paper_only"}


@pytest.mark.parametrize("weights,extra,expect", [
    ((0.6, 0.6), {}, "A1"),
    ((1.2, -0.2), {}, "A2"),
    ((0.7, 0.3), {}, "A4"),
    ((0.5, 0.1), {}, "A1"),
])
def test_weight_violations(tmp_path, weights, extra, expect):
    assert expect in ids(run(doc(weights), tmp_path))


def test_cash_floor_cvar_turnover_and_paper(tmp_path):
    d = doc((0.55, 0.45))
    d["policy"]["constraints"]["cash_floor"] = 0.6
    assert "A5" in ids(run(d, tmp_path))
    d = doc(); d["proposal"]["cvar"] = 0.09
    assert "A3" in ids(run(d, tmp_path))
    d = doc(); d["proposal"]["turnover"] = 0.9
    assert "A6" in ids(run(d, tmp_path))
    d = doc(execution_gate={"broker_execution_allowed": True})
    assert "A7" in ids(run(d, tmp_path))
    d = doc(order_plan={"mode": "live"})
    assert "A7" in ids(run(d, tmp_path))


def test_missing_budget_fails_closed(tmp_path):
    d = doc(); d["policy"]["allocation"].pop("es_budget")
    assert "A3" in ids(run(d, tmp_path))


def test_no_candidate_proposal_means_no_checks(tmp_path):
    d = doc(); d["proposal"] = {"status": "not_ready"}
    s = run(d, tmp_path)
    assert s["violations"] == []
    assert [c["check"] for c in s["checked"]] == ["paper_only"]      # only proposal-independent checks run


def test_unledgered_candidate_makes_registry_invalid(tmp_path):
    reg = {"axioms": [ax(id="S", kind="strategy", status="shadow", rule="r", kill_condition="k",
                         evidence_class="empirical_robust", check=None)]}
    s = run(doc(), tmp_path, {"axioms": reg["axioms"], })
    assert s["status"] == "invalid"        # shadow strategy with no ledger events -> fail closed


# ---------- tax-linked axioms ----------
def tax_doc(tmp_path, cost_ok=True, year=2026, weights=(0.3, 0.7)):
    d = {"asof": "2026-11-08",
         "book": {"total_market_value": 100000.0, "positions": [
             {"ticker": "IAU", "market_value": 60000.0, "quantity": 600.0, "price": 100.0, "weight": 0.6},
             {"ticker": "CASH", "market_value": 40000.0, "quantity": 40000.0, "price": 1.0, "weight": 0.4}]},
         "policy": {"allocation": {"es_budget": 0.5, "alpha": 0.9}},
         "strategic": {"assets": ["IAU", "CASH"], "mu": [-0.002, 0.0]},
         "proposal": {"status": "candidate", "assets": ["IAU", "CASH"], "weights": list(weights),
                      "cvar": 0.01, "turnover": 0.6, "trading_cost": 0.0001}}
    law = tmp_path / "law"
    law.mkdir(exist_ok=True)
    (law / f"{year}.yaml").write_text(yaml.safe_dump({"year": year, "asset_rates": {
        "ordinary": 0.4, "long_term": 0.2, "gold_long_term": 0.3}}))
    lots = tmp_path / "l.csv"
    lots.write_text("ticker,quantity,cost_basis_per_unit,acquired_at,account,tax_character\n"
                    "IAU,600,50,2024-01-01,v,long_term\n")
    d = prepare(d, profile_path=tmp_path / "none.yaml", lots_path=lots, law_dir=law, year=year)
    return evaluate(d) if cost_ok else d


def test_edge_over_cost_axiom_blocks_and_gate_does_not_double_report(tmp_path):
    d = axioms.apply(tax_doc(tmp_path), REG, LED)
    assert "A-EDGE-OVER-COST" in ids(d["axioms"])
    out = gate.apply(d)["gate"]
    assert out["act"] is False
    assert out["research_risk_screen_passed"] is False
    assert "axiom_violation:A-EDGE-OVER-COST" in out["reason_codes"]


def test_edge_over_cost_axiom_lets_a_needed_risk_cut_through(tmp_path):
    d = tax_doc(tmp_path)
    d["policy"]["allocation"]["es_budget"] = 0.05
    d["scenarios"] = {"assets": ["IAU", "CASH"], "returns": [[-0.1, 0.0]] * 5 + [[0.01, 0.0]] * 15}
    section = axioms.apply(d, REG, LED)["axioms"]
    assert "A-EDGE-OVER-COST" not in ids(section)
    assert "tail_loss_over_budget" in next(
        c["detail"] for c in section["checked"] if c["id"] == "A-EDGE-OVER-COST")


def test_unpriced_trade_is_blocked(tmp_path):
    d = tax_doc(tmp_path, cost_ok=False)
    assert "A-COSTS-PRICED" in ids(axioms.apply(d, REG, LED)["axioms"])


def test_stale_tax_law_warns_only(tmp_path):
    d = tax_doc(tmp_path, year=2025)
    s = axioms.apply(d, REG, LED)["axioms"]
    v = {x["id"]: x["severity"] for x in s["violations"]}
    assert v["A-TAX-LAW-CURRENT"] == "warn"
    g = gate.apply(axioms.apply(d, REG, LED))["gate"]
    # A warning is reported beside the gate, never as a blocking reason code.
    assert "A-TAX-LAW-CURRENT" in g["axiom_warnings"]
    assert "axiom_violation:A-TAX-LAW-CURRENT" not in g["reason_codes"]


# ---------- gate authority ----------
def test_gate_blocks_on_invalid_registry_and_is_unchanged_without_axioms():
    base = {"proposal": {"status": "candidate", "assets": ["A"], "weights": [1.0], "cvar": 0.01, "turnover": 0.0},
            "policy": {"allocation": {"es_budget": 0.05}}}
    plain = gate.apply(base)["gate"]
    assert "axiom_warnings" not in plain
    assert not any(c.startswith("axiom") for c in plain["reason_codes"])
    bad = dict(base, axioms={"status": "invalid", "violations": []})
    g = gate.apply(bad)["gate"]
    assert g["act"] is False and "axioms_invalid" in g["reason_codes"]
    ok = dict(base, axioms={"status": "ready", "violations": [], "checked_checks": []})
    # A clean axioms section adds nothing and clears nothing.
    assert gate.apply(ok)["gate"]["reason_codes"] == plain["reason_codes"]
    assert gate.apply(ok)["gate"]["axiom_warnings"] == []


@pytest.mark.parametrize("section", ["ready", [], {"status": "ready", "violations": "x"},
                                     {"status": "ready", "violations": [{"severity": "block"}]}])
def test_gate_fails_closed_on_malformed_axioms(section):
    base = {"proposal": {"status": "candidate", "assets": ["A"], "weights": [1.0], "cvar": 0.01,
                         "turnover": 0.0}, "policy": {"allocation": {"es_budget": 0.05}},
            "axioms": section}
    g = gate.apply(base)["gate"]
    assert g["act"] is False
    assert g["research_risk_screen_passed"] is False
    assert {"malformed_axioms", "axioms_invalid"} & set(g["reason_codes"])


def test_unknown_axiom_severity_blocks():
    d = {"proposal": {"status": "candidate"}, "policy": {"allocation": {"es_budget": 0.05}},
         "axioms": {"status": "ready", "violations": [{"id": "A-X", "severity": "odd"}]}}
    assert "axiom_violation:A-X" in gate.apply(d)["gate"]["reason_codes"]


def test_soft_estimate_cannot_override_an_axiom():
    d = {"proposal": {"status": "candidate", "assets": ["A"], "weights": [1.0], "cvar": 0.01, "turnover": 0.0,
                      "net_expected_return": 9.99},                       # enormous soft edge
         "policy": {"allocation": {"es_budget": 0.05}},
         "axioms": {"status": "ready", "checked_checks": [],
                    "violations": [{"id": "A-ES-BUDGET", "severity": "block", "priority": 1,
                                    "detail": "x", "title": "t"}]}}
    g = gate.apply(d)["gate"]
    assert g["act"] is False and "axiom_violation:A-ES-BUDGET" in g["reason_codes"]


def test_cli_validate_only_and_pipeline():
    r = subprocess.run([sys.executable, "scripts/rfa-axioms", "--validate-only"], cwd=ROOT,
                       capture_output=True, text=True, check=False)
    assert r.returncode == 0 and json.loads(r.stdout)["errors"] == []
    doc_in = {"schema": "rfa/1", "asof": "2026-11-10"}
    out = subprocess.run([sys.executable, "scripts/rfa-axioms"], cwd=ROOT, input=json.dumps(doc_in),
                         text=True, capture_output=True, check=True).stdout
    sec = json.loads(out)["axioms"]
    assert sec["status"] == "ready" and "S-TREND-FILTER" in [a["id"] for a in sec["advisory"]]


def test_brief_shows_axioms_and_escapes_untrusted_text():
    from rfa import brief

    d = {"proposal": {"status": "candidate"}, "gate": {"act": False, "reason_codes": ["x"]},
         "axioms": {"status": "ready", "checked": [{"id": "A-1"}],
                    "violations": [{"id": "A-1", "severity": "block", "title": "*bold*",
                                    "detail": "<b>x</b>"}],
                    "unenforced": ["A-2"], "advisory": [{"id": "S-1"}],
                    "validation": {"errors": []}}}
    text = brief.apply(d)["brief"]["text"]
    assert "## Axioms" in text and "BLOCK A-1" in text
    assert "<b>" not in text and "\\*bold\\*" in text
    assert "Declared but not enforced yet: A-2" in text and "S-1" in text


def test_brief_refuses_malformed_axioms_section():
    from rfa import brief

    with pytest.raises((TypeError, ValueError)):
        brief.apply({"axioms": {"status": "ready", "violations": "nope"}})
