"""Tax and cost layer: engine hand-calculations, lots, allocator, stage, gate, CLI."""
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import yaml

from reflexive.research.allocator import cvar_allocate
from rfa import allocate, gate
from rfa.tax import costs, stage
from rfa.tax.engine import TaxInputs, compute_tax, incremental_tax, marginal_rates, net_capital
from rfa.tax.law import LawError, bracket_tax, load_law
from rfa.tax.lots import Lot, build_lots, holding_term, plan_sale, wash_sale_flag
from rfa.tax.planning import entity_scenarios

ROOT = Path(__file__).resolve().parents[1]
LAW = load_law(2026)
BASE = TaxInputs(filing_status="single", wages=185000.0)


def test_baseline_matches_hand_calculation():
    r = compute_tax(BASE, LAW)
    assert r["taxable_income"] == pytest.approx(293900)
    assert r["federal_income_tax"] == pytest.approx(71634.25)
    assert r["nj_tax"] == pytest.approx(17557.05)
    assert r["additional_medicare"] == pytest.approx(990)
    assert r["niit"] == 0
    assert r["federal_ordinary_marginal_rate"] == 0.35


def test_bracket_tax_and_unknown_year_fallback():
    assert bracket_tax([[0, 0.10], [10000, 0.20]], 15000) == pytest.approx(2000)
    with pytest.raises(LawError):
        load_law(2010)
    assert load_law(2030).fallback


def test_marginal_rates_by_character():
    m = marginal_rates(BASE, LAW)
    assert m["short_term_gain"]["total"] == pytest.approx(0.4517, abs=1e-4)
    assert m["long_term_gain"]["total"] == pytest.approx(0.2517, abs=1e-4)   # 15% fed + 0% NIIT here + NJ 8.97% + ...
    assert m["collectible_gain"]["total"] == pytest.approx(0.3817, abs=1e-4)
    assert m["treasury_interest"]["nj_tax"] == 0
    assert m["long_term_gain"]["total"] < m["collectible_gain"]["total"] < m["short_term_gain"]["total"]


def test_loss_netting_and_limit():
    cg = net_capital(-10000, 0, 2000, 3000, 0, 0)
    assert cg["loss_deduction"] == pytest.approx(3000)
    assert incremental_tax(BASE, {"st_gain": -3000}, LAW)["total"] < 0


def test_nj_has_no_ltcg_preference_and_no_loss_carryover():
    inc = incremental_tax(BASE, {"lt_gain": 10000}, LAW)
    assert inc["nj_tax"] == pytest.approx(10000 * 0.0637)     # same 6.37% bracket as wages; taxed as ordinary income, no preference
    loss = incremental_tax(BASE, {"st_gain": -10000}, LAW)
    assert loss["nj_tax"] == pytest.approx(0)      # NJ does not allow net capital loss against wages


def test_filing_status_changes_rates():
    mfj = marginal_rates(TaxInputs(filing_status="mfj", wages=185000.0), LAW)
    assert mfj["business_profit"]["total"] < marginal_rates(BASE, LAW)["business_profit"]["total"]


def test_llc_profit_pays_medicare_only_and_no_qbi_for_sstb():
    inc = incremental_tax(BASE.plus(business_sstb=True), {"business_profit": 50000}, LAW)
    assert inc["self_employment_tax"] == pytest.approx(50000 * 0.9235 * 0.029)
    r = compute_tax(BASE.plus(business_profit=50000, business_sstb=True), LAW)
    assert r["qbi_deduction"] == 0
    r2 = compute_tax(TaxInputs(filing_status="single", wages=50000, business_profit=50000,
                               business_sstb=True), LAW)
    assert r2["qbi_deduction"] > 0


def test_entity_scenarios_planned_llc_and_unmodelled_type():
    s = entity_scenarios(BASE, LAW, {"name": "x", "type": "single_member_llc", "sstb": None})
    assert s["modelled"] and s["sstb_assumed"] and len(s["scenarios"]) == 3
    assert not entity_scenarios(BASE, LAW, {"type": "c_corp"})["modelled"]


# ---------------- lots ----------------
def test_holding_term_boundary():
    assert holding_term(date(2025, 11, 8), date(2026, 11, 8)) == "short"    # needs MORE than a year
    assert holding_term(date(2025, 11, 8), date(2026, 11, 9)) == "long"
    assert holding_term(None, date(2026, 11, 9)) == "short"


def test_plan_sale_fails_closed_and_min_tax_prefers_long_term_high_basis():
    unknown = plan_sale([Lot("X", 1000, None, None)], 1000, date(2026, 11, 8), {"short": .45, "long": .25})
    assert unknown["short_gain"] == 1000 and unknown["basis_unknown"] and unknown["date_unknown"]
    lots = [Lot("X", 1000, 200, date(2026, 6, 1)), Lot("X", 1000, 900, date(2024, 1, 1))]
    sale = plan_sale(lots, 1000, date(2026, 11, 8), {"short": .45, "long": .25})
    assert sale["long_gain"] == pytest.approx(100) and sale["short_gain"] == 0
    fifo = plan_sale(lots, 1000, date(2026, 11, 8), {"short": .45, "long": .25}, "fifo")
    assert fifo["long_gain"] == pytest.approx(100)


def test_wash_sale_flag():
    buys = [{"ticker": "IAU", "date": "2026-10-20"}]
    assert wash_sale_flag("IAU", -500, date(2026, 11, 8), buys, True)
    assert not wash_sale_flag("IAU", 500, date(2026, 11, 8), buys, True)
    assert not wash_sale_flag("IAU", -500, date(2026, 11, 8), buys, False)
    assert not wash_sale_flag("IAU", -500, date(2026, 12, 30), buys, True)


def test_build_lots_from_book_and_csv():
    pos = [{"ticker": "IAU", "market_value": 1000.0, "quantity": 10.0, "price": 100.0}]
    book = build_lots(pos, [])
    assert book["IAU"][0].basis is None
    rows = [{"ticker": "IAU", "quantity": 4.0, "cost_per_unit": 50.0, "acquired": date(2020, 1, 1),
             "account": None}]
    assert build_lots(pos, rows)["IAU"][0].value == pytest.approx(400.0)


def test_costs_classification():
    assert costs.asset_info("IAU")["character"] == "collectible"
    assert costs.asset_info("ZZZ")["known_ticker"] is False
    assert costs.asset_info("IAU", {"IAU": {"txn_bps": 9}})["txn_bps"] == 9


# ---------------- allocator ----------------
@pytest.fixture()
def scen():
    rng = np.random.default_rng(3)
    S = 2000
    return np.column_stack([rng.normal(0.004, 0.03, S), np.full(S, 0.003)])


def test_symmetric_unchanged_without_cost_sell(scen):
    a = cvar_allocate(scen, np.array([0.01, 0.003]), np.array([0.5, 0.5]), np.zeros(2), 0.2, [1, 1])
    b = cvar_allocate(scen, np.array([0.01, 0.003]), np.array([0.5, 0.5]), np.zeros(2), 0.2, [1, 1],
                      cost_sell=np.zeros(2))
    assert np.allclose(a["w"], b["w"], atol=1e-6)


def test_sell_tax_blocks_marginal_sale_but_not_buying(scen):
    mu = np.array([0.002, 0.003])                     # slightly prefers cash
    w0 = np.array([0.5, 0.5])
    free = cvar_allocate(scen, mu, w0, np.zeros(2), 0.2, [1, 1])
    taxed = cvar_allocate(scen, mu, w0, np.zeros(2), 0.2, [1, 1], cost_sell=np.array([0.45, 0.0]))
    assert free["w"][0] < 0.5 - 1e-6
    assert taxed["w"][0] == pytest.approx(0.5, abs=1e-6)      # tax exceeds the 0.1% edge: hold
    buy = cvar_allocate(scen, np.array([0.01, 0.003]), np.array([0.2, 0.8]), np.zeros(2), 0.2, [1, 1],
                        cost_sell=np.array([0.45, 0.0]))
    assert buy["w"][0] > 0.2 + 1e-6                             # buying the asset is not taxed
    with pytest.raises(ValueError):
        cvar_allocate(scen, mu, w0, np.array([0.1, 0.1]), 0.2, [1, 1], cost_sell=np.array([0.0, 0.0]))


# ---------------- stage + gate ----------------
def _doc(basis=None):
    return {"schema": "rfa/1", "asof": "2026-11-08",
            "book": {"total_market_value": 100000.0, "positions": [
                {"ticker": "IAU", "market_value": 60000.0, "quantity": 600.0, "price": 100.0, "weight": 0.6},
                {"ticker": "CASH", "market_value": 40000.0, "quantity": 40000.0, "price": 1.0, "weight": 0.4}]},
            "policy": {"allocation": {"es_budget": 0.5, "alpha": 0.9}},
            "strategic": {"assets": ["IAU", "CASH"], "mu": [0.0, 0.0]},
            "scenarios": {"assets": ["IAU", "CASH"], "returns": [[-0.02, 0.0]] * 5 + [[0.01, 0.0]] * 15}}


def _profile(tmp_path, **kw):
    prof = {"filing_status": "single", "filing_status_confirmed": True,
            "wages": [{"annual": 185000}], "assets": {"IAU": {"txn_bps": 3}}}
    prof.update(kw)
    p = tmp_path / "p.yaml"
    p.write_text(yaml.safe_dump(prof))
    return str(p)


def _lots(tmp_path, basis_per_unit):
    f = tmp_path / "lots.csv"
    f.write_text(f"ticker,quantity,cost_per_unit,acquired,account\nIAU,600,{basis_per_unit},2024-01-01,v\n")
    return str(f)


def test_prepare_uses_known_basis_and_flags_unknown(tmp_path):
    unknown = stage.prepare(_doc(), _profile(tmp_path), str(tmp_path / "none.csv"))["tax"]
    assert unknown["per_asset"]["IAU"]["sell_tax_per_dollar"] > 0.4
    assert any("IAU: cost basis" in m for m in unknown["missing_inputs"])
    known = stage.prepare(_doc(), _profile(tmp_path), _lots(tmp_path, 99.0))["tax"]
    assert known["per_asset"]["IAU"]["sell_tax_per_dollar"] < 0.01 * 3          # ~1% gain at 38%
    assert not any("IAU: cost basis" in m for m in known["missing_inputs"])
    assert known["cost_vectors"]["cost_sell"][1] == 0.0                         # selling cash is free


def test_prepare_not_ready_without_law():
    d = _doc(); d["asof"] = "2010-01-01"
    assert stage.prepare(d)["tax"]["status"] == "not_ready"


def test_allocate_wires_tax_costs_and_gate_checks_edge(tmp_path):
    d = stage.prepare(_doc(), _profile(tmp_path), _lots(tmp_path, 50.0))
    d["strategic"]["mu"] = [-0.001, 0.0]            # mild preference to de-risk
    d["policy"]["allocation"]["es_budget"] = 0.5
    out = allocate.apply(d)
    assert out["proposal"]["trade_cost_model"] == "tax_aware_asymmetric"
    # sale of gold at ~$50/unit gain taxes ~38% of 50% of the position: allocator holds
    assert out["proposal"]["weights"][0] == pytest.approx(0.6, abs=1e-3)


def test_evaluate_and_gate_block_when_edge_below_cost(tmp_path):
    d = _doc()
    d["proposal"] = {"status": "candidate", "assets": ["IAU", "CASH"], "weights": [0.3, 0.7],
                     "cvar": 0.01, "turnover": 0.6}
    d["strategic"]["mu"] = [0.0, 0.002]
    d = stage.prepare(d, _profile(tmp_path), _lots(tmp_path, 50.0))
    d = stage.evaluate(d, _profile(tmp_path), _lots(tmp_path, 50.0))
    imp = d["tax"]["proposal_impact"]
    assert imp["realized"]["long_term_collectible"] == pytest.approx(30000 * 0.5)
    assert imp["tax_total"] > 5000 and imp["expected_benefit"] > 0
    out = gate.apply(d)
    assert out["gate"]["act"] is False and "edge_below_cost_after_tax" in out["gate"]["reason_codes"]


def test_gate_allows_risk_driven_sale_despite_cost(tmp_path):
    d = _doc()
    d["policy"]["allocation"]["es_budget"] = 0.001       # current book violates the budget
    d["proposal"] = {"status": "candidate", "assets": ["IAU", "CASH"], "weights": [0.3, 0.7],
                     "cvar": 0.0005, "turnover": 0.6}
    d = stage.prepare(d, _profile(tmp_path), _lots(tmp_path, 50.0))
    d = stage.evaluate(d, _profile(tmp_path), _lots(tmp_path, 50.0))
    assert d["tax"]["proposal_impact"]["risk_driven"] is True
    assert "edge_below_cost_after_tax" not in gate.apply(d)["gate"]["reason_codes"]


def test_gate_unchanged_without_tax_section():
    d = {"proposal": {"status": "candidate", "assets": ["A"], "weights": [1.0], "cvar": 0.01, "turnover": 0.0},
         "policy": {"allocation": {"es_budget": 0.05}}}
    out = gate.apply(d)["gate"]
    assert out["act"] and out["reason_codes"] == ["all_gate_checks_passed"] and out["tax"] is None


def test_wash_sale_loss_flagged(tmp_path):
    d = _doc()
    d["proposal"] = {"status": "candidate", "assets": ["IAU", "CASH"], "weights": [0.3, 0.7],
                     "cvar": 0.01, "turnover": 0.6}
    prof = _profile(tmp_path, recent_purchases=[{"ticker": "IAU", "date": "2026-10-20"}])
    d = stage.evaluate(stage.prepare(d, prof, _lots(tmp_path, 150.0)), prof, _lots(tmp_path, 150.0))
    assert "wash_sale_loss_disallowed" in d["tax"]["proposal_impact"]["flags"]


def test_planned_entity_is_off_until_active(tmp_path):
    ent = {"name": "svc", "type": "single_member_llc", "status": "planned", "annual_net_profit": 80000}
    off = stage.prepare(_doc(), _profile(tmp_path, entities=[ent]))["tax"]
    assert off["baseline"]["taxable_income"] == pytest.approx(293900) and off["entity_scenarios"]
    on = stage.prepare(_doc(), _profile(tmp_path, entities=[{**ent, "status": "active"}]))["tax"]
    assert on["baseline"]["taxable_income"] > 293900 and not on["entity_scenarios"]


def test_cli_pipeline(tmp_path):
    doc = subprocess.run([sys.executable, "scripts/rfa-book", "--holdings", "portfolio/holdings.csv"],
                         cwd=ROOT, input=json.dumps({"schema": "rfa/1", "asof": "2026-11-08"}),
                         text=True, capture_output=True, check=True).stdout
    out = subprocess.run([sys.executable, "scripts/rfa-tax", "--mode", "prepare"], cwd=ROOT, input=doc,
                         text=True, capture_output=True, check=True).stdout
    tax = json.loads(out)["tax"]
    assert tax["status"] == "ready" and tax["jurisdiction"]["zip"] == "07928"
