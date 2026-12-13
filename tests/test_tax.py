"""Detailed tax engine: hand calculations, lots, entity planning and stage.

The allocator, gate and CLI wiring tests from the original branch are not
ported: main's tax pipeline (rfa.tax.prepare/evaluate with tax_costs) is the
newer design and stays as it is.
"""

from datetime import date
from pathlib import Path

import pytest
import yaml

from rfa.tax import costs, stage
from rfa.tax.engine import (
    TaxInputs,
    compute_tax,
    incremental_tax,
    marginal_rates,
    net_capital,
)
from rfa.tax.law import LawError, bracket_tax, load_law
from rfa.tax.lots import Lot, build_lots, holding_term, plan_sale, wash_sale_flag
from rfa.tax.planning import entity_scenarios

ROOT = Path(__file__).resolve().parents[1]
LAW = load_law(2026)
# Synthetic wages chosen inside the 35% federal bracket (the sanitized
# snapshot changed the wage figure but kept the original expectations).
BASE = TaxInputs(filing_status="single", wages=420000.0)


def test_baseline_matches_hand_calculation():
    r = compute_tax(BASE, LAW)
    # Hand calculation from data/tax/law/2026.yaml (single filer, $420,000 wages):
    # federal 1,240 + 4,560 + 12,166 + 23,058 + 17,424 + 51,686.25;
    # NJ 280 + 262.50 + 175 + 1,933.75 + 21,912.80 on $419,000 after exemption.
    assert r["taxable_income"] == pytest.approx(403900)
    assert r["federal_income_tax"] == pytest.approx(110134.25)
    assert r["nj_tax"] == pytest.approx(24564.05)
    assert r["additional_medicare"] == pytest.approx(1980)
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
    assert m["long_term_gain"]["total"] == pytest.approx(
        0.2517, abs=1e-4
    )  # 15% fed + 0% NIIT here + NJ 8.97% + ...
    assert m["collectible_gain"]["total"] == pytest.approx(0.3817, abs=1e-4)
    assert m["treasury_interest"]["nj_tax"] == 0
    assert (
        m["long_term_gain"]["total"]
        < m["collectible_gain"]["total"]
        < m["short_term_gain"]["total"]
    )


def test_loss_netting_and_limit():
    cg = net_capital(-10000, 0, 2000, 3000, 0, 0)
    assert cg["loss_deduction"] == pytest.approx(3000)
    assert incremental_tax(BASE, {"st_gain": -3000}, LAW)["total"] < 0


def test_nj_has_no_ltcg_preference_and_no_loss_carryover():
    inc = incremental_tax(BASE, {"lt_gain": 10000}, LAW)
    assert inc["nj_tax"] == pytest.approx(
        10000 * 0.0637
    )  # same 6.37% bracket as wages; taxed as ordinary income, no preference
    loss = incremental_tax(BASE, {"st_gain": -10000}, LAW)
    assert loss["nj_tax"] == pytest.approx(
        0
    )  # NJ does not allow net capital loss against wages


def test_filing_status_changes_rates():
    mfj = marginal_rates(TaxInputs(filing_status="mfj", wages=185000.0), LAW)
    assert (
        mfj["business_profit"]["total"]
        < marginal_rates(BASE, LAW)["business_profit"]["total"]
    )


def test_llc_profit_pays_medicare_only_and_no_qbi_for_sstb():
    inc = incremental_tax(
        BASE.plus(business_sstb=True), {"business_profit": 50000}, LAW
    )
    assert inc["self_employment_tax"] == pytest.approx(50000 * 0.9235 * 0.029)
    r = compute_tax(BASE.plus(business_profit=50000, business_sstb=True), LAW)
    assert r["qbi_deduction"] == 0
    r2 = compute_tax(
        TaxInputs(
            filing_status="single",
            wages=50000,
            business_profit=50000,
            business_sstb=True,
        ),
        LAW,
    )
    assert r2["qbi_deduction"] > 0


def test_entity_scenarios_planned_llc_and_unmodelled_type():
    s = entity_scenarios(
        BASE, LAW, {"name": "x", "type": "single_member_llc", "sstb": None}
    )
    assert s["modelled"] and s["sstb_assumed"] and len(s["scenarios"]) == 3
    assert not entity_scenarios(BASE, LAW, {"type": "c_corp"})["modelled"]


# ---------------- lots ----------------
def test_holding_term_boundary():
    assert (
        holding_term(date(2025, 11, 8), date(2026, 11, 8)) == "short"
    )  # needs MORE than a year
    assert holding_term(date(2025, 11, 8), date(2026, 11, 9)) == "long"
    assert holding_term(None, date(2026, 11, 9)) == "short"


def test_plan_sale_fails_closed_and_min_tax_prefers_long_term_high_basis():
    unknown = plan_sale(
        [Lot("X", 1000, None, None)],
        1000,
        date(2026, 11, 8),
        {"short": 0.45, "long": 0.25},
    )
    assert (
        unknown["short_gain"] == 1000
        and unknown["basis_unknown"]
        and unknown["date_unknown"]
    )
    lots = [
        Lot("X", 1000, 200, date(2026, 6, 1)),
        Lot("X", 1000, 900, date(2024, 1, 1)),
    ]
    sale = plan_sale(lots, 1000, date(2026, 11, 8), {"short": 0.45, "long": 0.25})
    assert sale["long_gain"] == pytest.approx(100) and sale["short_gain"] == 0
    fifo = plan_sale(
        lots, 1000, date(2026, 11, 8), {"short": 0.45, "long": 0.25}, "fifo"
    )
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
    rows = [
        {
            "ticker": "IAU",
            "quantity": 4.0,
            "cost_per_unit": 50.0,
            "acquired": date(2020, 1, 1),
            "account": None,
        }
    ]
    assert build_lots(pos, rows)["IAU"][0].value == pytest.approx(400.0)


def test_costs_classification():
    assert costs.asset_info("IAU")["character"] == "collectible"
    assert costs.asset_info("ZZZ")["known_ticker"] is False
    assert costs.asset_info("IAU", {"IAU": {"txn_bps": 9}})["txn_bps"] == 9


# ---------------- stage ----------------
def _doc(basis=None):
    return {
        "schema": "rfa/1",
        "asof": "2026-11-08",
        "book": {
            "total_market_value": 100000.0,
            "positions": [
                {
                    "ticker": "IAU",
                    "market_value": 60000.0,
                    "quantity": 600.0,
                    "price": 100.0,
                    "weight": 0.6,
                },
                {
                    "ticker": "CASH",
                    "market_value": 40000.0,
                    "quantity": 40000.0,
                    "price": 1.0,
                    "weight": 0.4,
                },
            ],
        },
        "policy": {"allocation": {"es_budget": 0.5, "alpha": 0.9}},
        "strategic": {"assets": ["IAU", "CASH"], "mu": [0.0, 0.0]},
        "scenarios": {
            "assets": ["IAU", "CASH"],
            "returns": [[-0.02, 0.0]] * 5 + [[0.01, 0.0]] * 15,
        },
    }


def _profile(tmp_path, **kw):
    prof = {
        "filing_status": "single",
        "filing_status_confirmed": True,
        "wages": [{"annual": 420000}],
        "assets": {"IAU": {"txn_bps": 3}},
    }
    prof.update(kw)
    p = tmp_path / "p.yaml"
    p.write_text(yaml.safe_dump(prof))
    return str(p)


def _lots(tmp_path, basis_per_unit):
    f = tmp_path / "lots.csv"
    f.write_text(
        f"ticker,quantity,cost_per_unit,acquired,account\nIAU,600,{basis_per_unit},2024-01-01,v\n"
    )
    return str(f)


def test_prepare_uses_known_basis_and_flags_unknown(tmp_path):
    unknown = stage.prepare(_doc(), _profile(tmp_path), str(tmp_path / "none.csv"))[
        "tax"
    ]
    assert unknown["per_asset"]["IAU"]["sell_tax_per_dollar"] > 0.4
    assert any("IAU: cost basis" in m for m in unknown["missing_inputs"])
    known = stage.prepare(_doc(), _profile(tmp_path), _lots(tmp_path, 99.0))["tax"]
    assert (
        known["per_asset"]["IAU"]["sell_tax_per_dollar"] < 0.01 * 3
    )  # ~1% gain at 38%
    assert not any("IAU: cost basis" in m for m in known["missing_inputs"])
    assert known["cost_vectors"]["cost_sell"][1] == 0.0  # selling cash is free


def test_prepare_not_ready_without_law():
    d = _doc()
    d["asof"] = "2010-01-01"
    assert stage.prepare(d)["tax"]["status"] == "not_ready"


def test_wash_sale_loss_flagged(tmp_path):
    d = _doc()
    d["proposal"] = {
        "status": "candidate",
        "assets": ["IAU", "CASH"],
        "weights": [0.3, 0.7],
        "cvar": 0.01,
        "turnover": 0.6,
    }
    prof = _profile(
        tmp_path, recent_purchases=[{"ticker": "IAU", "date": "2026-10-20"}]
    )
    d = stage.evaluate(
        stage.prepare(d, prof, _lots(tmp_path, 150.0)), prof, _lots(tmp_path, 150.0)
    )
    assert "wash_sale_loss_disallowed" in d["tax"]["proposal_impact"]["flags"]


def test_planned_entity_is_off_until_active(tmp_path):
    ent = {
        "name": "svc",
        "type": "single_member_llc",
        "status": "planned",
        "annual_net_profit": 80000,
    }
    off = stage.prepare(_doc(), _profile(tmp_path, entities=[ent]))["tax"]
    assert (
        off["baseline"]["taxable_income"] == pytest.approx(403900)
        and off["entity_scenarios"]
    )
    on = stage.prepare(
        _doc(), _profile(tmp_path, entities=[{**ent, "status": "active"}])
    )["tax"]
    assert on["baseline"]["taxable_income"] > 403900 and not on["entity_scenarios"]
