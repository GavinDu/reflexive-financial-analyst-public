"""Detailed tax engine: hand calculations, lots, rates for the pipeline, entity planning."""

from datetime import date
from pathlib import Path

import pytest
import yaml

from rfa.tax import costs, prepare
from rfa.tax.engine import (
    TaxInputs,
    compute_tax,
    incremental_tax,
    marginal_rates,
    net_capital,
)
from rfa.tax.law import LawError, bracket_tax, load_law
from rfa.tax.lots import (
    Lot,
    held_lots,
    holding_term,
    plan_sale,
    sale_tax,
    wash_sale_flag,
)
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


def _row(quantity, basis, acquired, character="long_term"):
    return {"ticker": "IAU", "quantity": quantity, "cost_basis_per_unit": basis,
            "acquired_at": acquired, "account": "a", "tax_character": character}


def test_held_lots_are_valued_at_todays_price():
    rows = [_row(4.0, 50.0, "2020-01-01"), _row(6.0, 90.0, "2026-10-01", "tax_advantaged")]
    first, second = held_lots("IAU", 1000.0, 10.0, rows)
    assert (first.value, first.basis, first.acquired) == (400.0, 200.0, date(2020, 1, 1))
    assert (second.value, second.basis) == (600.0, 600.0)  # no gain to tax in an IRA
    assert held_lots("IAU", 1000.0, None, rows) is None
    assert held_lots("IAU", None, 10.0, rows) is None
    with pytest.raises(ValueError, match="lots add up to 10 shares, not 12"):
        held_lots("IAU", 1000.0, 12.0, rows)


def test_sale_tax_is_on_the_gain_and_never_counts_a_loss_as_a_saving():
    today, rates = date(2026, 11, 8), {"short": 0.4, "long": 0.2}
    held = [
        Lot("T", 1000.0, 1200.0, date(2020, 1, 1)),  # a loss of 200
        Lot("T", 1000.0, 600.0, date(2020, 1, 1)),  # a long-term gain of 400
        Lot("T", 1000.0, 600.0, date(2026, 10, 1)),  # a short-term gain of 400
    ]
    assert sale_tax(held, 1000.0, today, rates) == {
        "tax": 0.0, "gain": 0.0, "loss_not_counted": pytest.approx(200.0)}
    assert sale_tax(held, 2000.0, today, rates)["tax"] == pytest.approx(80.0)
    assert sale_tax(held, 3000.0, today, rates)["tax"] == pytest.approx(240.0)
    # So the average on selling it all is never too low for a smaller sale.
    whole = sale_tax(held, 3000.0, today, rates)["tax"] / 3000.0
    assert all(sale_tax(held, d, today, rates)["tax"] <= whole * d + 1e-9
               for d in (1.0, 500.0, 1500.0, 2500.0, 3000.0))
    with pytest.raises(ValueError, match="larger than the lots"):
        sale_tax(held, 3500.0, today, rates)


def test_costs_classification():
    assert costs.asset_info("IAU")["character"] == "collectible"
    assert costs.asset_info("ZZZ")["known_ticker"] is False
    assert costs.asset_info("IAU", {"IAU": {"txn_bps": 9}})["txn_bps"] == 9


# ---------------- rates for the pipeline ----------------
def _profile(tmp_path, **kw):
    prof = {"tax_year": 2026, "filing_status": "single", "state": "NJ", "w2_wages": 420000}
    prof.update(kw)
    p = tmp_path / "p.yaml"
    p.write_text(yaml.safe_dump(prof))
    return p


def test_engine_rates_feed_the_same_pipeline(tmp_path):
    out = prepare({"schema": "rfa/1", "book": {"positions": []}}, rates="engine",
                  profile_path=_profile(tmp_path), lots_path=tmp_path / "none.csv")["tax_costs"]
    want = marginal_rates(TaxInputs(filing_status="single", wages=420000.0), load_law(2026))
    rates = out["law"]["asset_rates"]
    assert rates["ordinary"] == pytest.approx(want["short_term_gain"]["total"])
    assert rates["long_term"] == pytest.approx(want["long_term_gain"]["total"])
    assert rates["gold_long_term"] == pytest.approx(want["collectible_gain"]["total"])
    assert out["rates_source"] == "engine"
    assert any("retirement_contributions" in text for text in out["inputs_to_confirm"])


@pytest.mark.parametrize("change, match", [
    ({"state": "CA"}, "New Jersey only"),
    ({"filing_status": "head_of_household"}, "filing_status"),
    ({"w2_wages": None}, "w2_wages"),
])
def test_engine_rates_refuse_what_they_cannot_work_out(tmp_path, change, match):
    with pytest.raises(ValueError, match=match):
        prepare({"book": {"positions": []}}, rates="engine",
                profile_path=_profile(tmp_path, **change), lots_path=tmp_path / "none.csv")
