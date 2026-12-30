"""The path from your holdings to an allocation proposal, one test group for each rule.

Tax falls on gains, lot by lot. A trade is judged by what it improves. A cut that brings
losses back inside the budget passes. A target mix pulls the portfolio, also into funds not
held yet. A fund in two accounts is one position. Cash interest counts once. Your own files
stay out of the repository. All numbers here are made up.
"""

from __future__ import annotations

import subprocess
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from reflexive.bayes.ledger import PredictionLedger, score_portfolio_forecasts
from reflexive.platform import daily
from reflexive.platform.portfolio import portfolio_returns, snapshot, ticker_weights
from reflexive.research.target_mix import target_bounds
from rfa.allocate import apply as allocate
from rfa.book import apply as book
from rfa.constrain import apply as constrain
from rfa.gate import apply as gate
from rfa.orders import apply as orders
from rfa.policy import apply as policy
from rfa.portfolio_files import portfolio_file
from rfa.scenarios import apply as scenarios
from rfa.strategic import apply as strategic
from rfa.tax import evaluate, prepare
from rfa.trade_case import repairs

ROOT = Path(__file__).resolve().parents[1]
ASOF = "2026-11-06T15:00:00Z"
HOLDINGS = (
    "ticker,quantity,cost_basis,market_value,account,notes\n"
    "VTI,60,,6000,taxable,\n"
    "VTI,20,,2000,ira,\n"
    "CASH,1000,1,1000,bank,\n"
    "CASH,1000,1,1000,taxable,\n"
)
LOTS = (
    "ticker,quantity,cost_basis_per_unit,acquired_at,account,tax_character\n"
    "VTI,40,80,2020-01-02,taxable,long_term\n"
    "VTI,20,99,2026-09-01,taxable,short_term\n"
    "VTI,20,50,2020-01-02,ira,tax_advantaged\n"
)
CALM = [[0.01, 0.0]] * 57 + [[-0.02, 0.0]] * 3
ROUGH = [[0.01, 0.0]] * 57 + [[-0.20, 0.0]] * 3


@pytest.fixture()
def files(tmp_path):
    (tmp_path / "holdings.csv").write_text(HOLDINGS)
    (tmp_path / "lots.csv").write_text(LOTS)
    (tmp_path / "tax_law").mkdir()
    (tmp_path / "tax_law/2026.yaml").write_text(yaml.safe_dump(
        {"year": 2026, "asset_rates": {
            "ordinary": 0.4, "long_term": 0.2, "gold_long_term": 0.3}}))
    return tmp_path


def _quotes(*tickers):
    return {t: {"bid": 99.99, "ask": 100.01, "asof": "2026-11-06T14:59:00Z"} for t in tickers}


def _run(files, allocation, returns, *, tickers=("VTI",)):
    """Every stage from the holdings file to the gate, as in the README."""
    settings = {
        "allocation": {"es_budget": 0.1, "alpha": 0.95, **allocation},
        "gate": {"halt_new_risk": False},
        "final_target_risk": {
            "min_cash_weight": 0.05, "max_single_risky_weight": 0.95,
            "max_gross_leverage": 1.0, "max_scenario_cvar_loss": 0.1,
            "tail_confidence": 0.95, "max_quote_age_seconds": 900, "min_scenarios": 20},
    }
    (files / "policy.yaml").write_text(yaml.safe_dump(settings))
    doc = {"schema": "rfa/1", "asof": ASOF, "quotes": _quotes(*tickers)}
    doc = book(doc, holdings_file=str(files / "holdings.csv"))
    doc = policy(doc, str(files / "policy.yaml"))
    doc = strategic(scenarios(doc, returns))
    doc = prepare(doc, profile_path=files / "none.yaml", lots_path=files / "lots.csv",
                  law_dir=files / "tax_law")
    return gate(evaluate(constrain(allocate(doc))))


# ---------- tax on gains, by lot ----------
def _prepared(files, **book_change):
    doc = book({"schema": "rfa/1", "asof": ASOF}, holdings_file=str(files / "holdings.csv"))
    doc["book"].update(book_change)
    return prepare(doc, profile_path=files / "none.yaml", lots_path=files / "lots.csv",
                   law_dir=files / "tax_law")


def test_tax_is_charged_on_the_gain_of_each_lot(files):
    doc = _prepared(files)
    tax = doc["tax_costs"]
    # Gains: 40 x 20 long-term at 20%, 20 x 1 short-term at 40%, none taxed in the IRA.
    assert tax["asset_rates"]["VTI"] == pytest.approx((800 * 0.2 + 20 * 0.4) / 8000)
    assert tax["sell_blocked_tickers"] == []
    assert tax["lot_quantity_reconciled_to_book"] is True
    doc["proposal"] = {"status": "candidate", "assets": ["VTI", "CASH"],
                       "weights": [0.3, 0.7], "trading_cost": 0.0}
    row = evaluate(doc)["tax_costs"]["evaluation"]["rows"][0]
    # A sale of 5,000: the IRA's 2,000 and the short-term lot first, then 1,000 long-term.
    assert row["sell_value"] == pytest.approx(5000)
    assert row["estimated_tax"] == pytest.approx(20 * 0.4 + 200 * 0.2)
    assert row["taxable_gain"] == pytest.approx(220)


def test_each_sale_lot_names_its_account(files):
    lots = _prepared(files)["tax_costs"]["sale_lots"]["VTI"]["lots"]
    assert [(x["account"], x["sheltered"]) for x in lots] == [
        ("taxable", False), ("taxable", False), ("ira", True)]


def test_lots_that_do_not_add_up_block_the_sale(files):
    (files / "lots.csv").write_text(LOTS.replace("VTI,40,80", "VTI,30,80"))
    tax = _prepared(files)["tax_costs"]
    assert tax["sell_blocked_tickers"] == ["VTI"]
    assert tax["lot_quantity_reconciled_to_book"] is False
    assert any("lots add up to 70 shares, not 80" in x for x in tax["inputs_to_confirm"])


@pytest.mark.parametrize("change", [
    lambda t: t["VTI"]["lots"][0].update(basis=8000.0, value=1.0),
    lambda t: t["VTI"]["lots"].pop(),
    lambda t: t["VTI"].update(long_rate=True),
    lambda t: t["VTI"].update(short_rate=1.5),
    lambda t: t["VTI"].update(sold_on=None),
    lambda t: t.update(VTI=[]),
])
def test_edited_lots_are_refused(files, change):
    doc = _prepared(files)
    doc["proposal"] = {"status": "candidate", "assets": ["VTI", "CASH"],
                       "weights": [0.3, 0.7], "trading_cost": 0.0}
    change(doc["tax_costs"]["sale_lots"])
    with pytest.raises(ValueError):
        evaluate(doc)


# ---------- one position for a fund held in two accounts ----------
def test_two_accounts_are_one_position_in_every_stage(files):
    out = _run(files, {"cost": [0.0, 0.0]}, CALM)
    assert [(p["ticker"], p["weight"]) for p in out["book"]["positions"]] == [
        ("VTI", 0.8), ("CASH", 0.2)]
    assert len(out["book"]["account_positions"]) == 4
    assert out["strategic"]["prior_weights"] == {"VTI": 0.8, "CASH": 0.2}
    assert out["proposal"]["status"] == "candidate"
    assert "missing_or_invalid_final_target_evidence" not in out["gate"]["reason_codes"]


def test_an_unknown_part_leaves_the_total_unknown(files):
    (files / "holdings.csv").write_text(HOLDINGS.replace("VTI,20,,2000", "VTI,,,2000"))
    row = book({}, holdings_file=str(files / "holdings.csv"))["book"]["positions"][0]
    assert row["quantity"] is None and row["market_value"] == 8000


def test_the_daily_report_adds_up_accounts():
    days = pd.bdate_range("2026-01-01", periods=30)
    close = pd.DataFrame({"VTI": np.linspace(90, 100, 30), "GLD": 50.0}, index=days)
    held = pd.DataFrame({"ticker": ["VTI", "GLD", "VTI", "CASH"],
                         "quantity": [30.0, 80.0, 20.0, 1000.0],
                         "cost_basis": [80.0, 40.0, 90.0, 1.0],
                         "market_value": np.nan})
    snap = snapshot(held, close)
    weights = ticker_weights(snap["positions"])
    assert weights == pytest.approx({"VTI": 0.5, "GLD": 0.4, "CASH": 0.1})
    assert snap["summary"]["largest_position"] == "VTI"
    assert snap["summary"]["largest_weight"] == pytest.approx(0.5)
    assert len(snap["positions"]) == 4
    want = 0.5 * close["VTI"].pct_change().fillna(0)
    assert np.allclose(portfolio_returns(close, held), want)


# ---------- improvement, not level ----------
def test_the_level_of_return_is_not_a_benefit(files):
    out = _run(files, {"cost": [0.001, 0.0], "mu": [0.01, 0.0], "w_max": [0.75, 1.0]}, CALM)
    proposal = out["proposal"]
    # The portfolio still earns 0.75% a period, but the trade takes 0.05% away.
    assert proposal["expected_return"] == pytest.approx(0.0075)
    assert proposal["expected_benefit"] == pytest.approx(-0.0005)
    assert out["gate"]["expected_improvement"] == pytest.approx(-0.0005)
    assert out["gate"]["reason_codes"] == ["benefit_less_than_2x_all_in_cost"]
    # Neither the level alone nor a made-up benefit gets past.
    for change in ({"expected_benefit": 0.5}, {"expected_benefit": None}):
        doc = deepcopy(out)
        doc["proposal"].update(change)
        if change["expected_benefit"] is None:
            doc["strategic"].pop("mu")
        assert "invalid_tax_or_benefit_evidence" in gate(doc)["gate"]["reason_codes"]


def test_a_risk_cut_that_restores_the_loss_budget_passes_the_gate(files):
    out = _run(files, {"cost": [0.001, 0.0], "mu": [0.01, 0.0]}, ROUGH)
    # Today's 80% loses about 16% in the worst scenarios; the budget is 10%. The plan uses
    # all of it, and still sits inside a check that has no tolerance.
    assert 0.4 < out["proposal"]["weights"][0] < 0.6
    assert out["proposal"]["cvar"] <= 0.1
    assert out["proposal"]["cvar"] == pytest.approx(0.1, abs=1e-6)
    assert out["tax_costs"]["evaluation"]["estimated_tax"] > 0
    assert out["gate"]["cost_hurdle_waived_for"] == ["tail_loss_over_budget"]
    assert out["gate"]["reason_codes"] == ["independent_approval_required"]
    assert out["gate"]["research_risk_screen_passed"] is True
    assert out["gate"]["act"] is False
    assert orders(out)["order_plan"]["reason_code"] != "independent_final_target_gate_did_not_pass"


def test_a_proposal_cannot_declare_its_own_waiver(files):
    out = _run(files, {"cost": [0.001, 0.0], "mu": [0.01, 0.0], "w_max": [0.75, 1.0]}, CALM)
    out["proposal"]["risk_budget_repair"] = True
    out = gate(evaluate(out))["gate"]
    assert out["cost_hurdle_waived_for"] == []
    assert "benefit_less_than_2x_all_in_cost" in out["reason_codes"]


def test_a_waiver_lifts_only_the_cost_comparison(files):
    out = _run(files, {"cost": [0.001, 0.0]}, ROUGH)
    out["quotes"]["VTI"]["asof"] = "2026-11-01T00:00:00Z"
    out["tax_costs"]["evaluation"]["estimated_all_in_cost"] = 0.0
    codes = gate(out)["gate"]["reason_codes"]
    assert {"stale_or_future_quote", "tax_cost_components_do_not_reconcile"} <= set(codes)


# ---------- a target mix ----------
TARGET = {"target_weights": {"VTI": 0.5, "BND": 0.4, "CASH": 0.1}, "target_band": 0.05}
THREE = [[0.01, 0.002, 0.0]] * 57 + [[-0.05, -0.01, 0.0]] * 3


def test_the_target_mix_pulls_the_portfolio_and_buys_what_is_not_held(files):
    out = _run(files, {"cost": [0.001, 0.0, 0.001], **TARGET},
               [[a, c, b] for a, b, c in THREE], tickers=("VTI", "BND"))
    assert out["scenarios"]["assets"] == ["VTI", "CASH", "BND"]
    assert out["strategic"]["prior_source"] == "target_mix"
    assert out["strategic"]["prior_weights"] == {"VTI": 0.5, "CASH": 0.1, "BND": 0.4}
    assert out["strategic"]["current_weights"] == {"VTI": 0.8, "CASH": 0.2, "BND": 0.0}
    weights = dict(zip(out["proposal"]["assets"], out["proposal"]["weights"]))
    # The cheapest way back is to the edge of the bands, not to their middle.
    assert weights["VTI"] == pytest.approx(0.55, abs=1e-6)
    assert 0.35 - 1e-9 <= weights["BND"] <= 0.45 and 0.05 <= weights["CASH"] <= 0.15
    assert out["proposal"]["constraint_status"] == "passed"
    assert out["gate"]["cost_hurdle_waived_for"] == ["outside_target_mix"]
    assert out["gate"]["reason_codes"] == ["independent_approval_required"]
    # Nothing to sell of a fund that isn't held, so its missing lots block nothing.
    assert out["tax_costs"]["sell_blocked_tickers"] == []


def test_inside_the_bands_nothing_trades(files):
    out = _run(files, {"cost": [0.001, 0.0], "target_weights": {"VTI": 0.77, "CASH": 0.23},
                       "target_band": 0.05}, CALM)
    assert out["proposal"]["weights"] == [0.8, 0.2]
    assert out["proposal"]["turnover"] == 0
    assert "inside_no_trade_band" in out["gate"]["reason_codes"]


@pytest.mark.parametrize("change, status, reason", [
    ({"target_band": None}, "not_ready", "invalid_target_mix"),
    ({"target_weights": {"VTI": 1.0}}, "not_ready", "invalid_target_mix"),
    ({"target_weights": {"VTI": 0.5, "CASH": 0.4}}, "not_ready", "invalid_target_mix"),
    ({"target_weights": {"VTI": 0.4, "CASH": 0.5, "BND": 0.1}}, "not_ready",
     "invalid_target_mix"),
    ({"turnover_cap": 0.1}, "infeasible", "target_mix_needs_more_turnover"),
    ({"w_max": [1.0, 0.3]}, "infeasible", "target_mix_breaks_hard_limits"),
])
def test_a_mix_that_cannot_be_reached_says_why(files, change, status, reason):
    doc = book({"schema": "rfa/1", "asof": ASOF}, holdings_file=str(files / "holdings.csv"))
    doc["policy"] = {"allocation": {
        "es_budget": 0.1, "cost": [0.0, 0.0], "target_band": 0.05,
        "target_weights": {"VTI": 0.5, "CASH": 0.5}, **change}}
    doc["scenarios"] = {"assets": ["VTI", "CASH"], "returns": CALM}
    out = allocate(doc)["proposal"]
    assert (out["status"], out["reason_code"]) == (status, reason)


def test_a_mix_that_needs_a_blocked_sale_says_so(files):
    (files / "lots.csv").write_text(LOTS.splitlines(keepends=True)[0])
    doc = _prepared(files)
    doc["policy"] = {"allocation": {
        "es_budget": 0.1, "cost": [0.0, 0.0], "target_band": 0.05,
        "target_weights": {"VTI": 0.5, "CASH": 0.5}}}
    doc["scenarios"] = {"assets": ["VTI", "CASH"], "returns": CALM}
    assert allocate(doc)["proposal"]["reason_code"] == "target_mix_needs_a_blocked_sale"


def test_a_plan_outside_the_mix_is_caught_after_the_solver(files):
    out = _run(files, {"cost": [0.001, 0.0], "target_weights": {"VTI": 0.5, "CASH": 0.5},
                       "target_band": 0.05}, CALM)
    assert repairs(out) == ["outside_target_mix"]
    out["proposal"]["weights"] = [0.6, 0.4]
    assert repairs(out) == []
    assert "target_band_breached" in constrain(out)["proposal"]["reason_codes"]


def test_target_bounds_need_a_full_mix():
    assert target_bounds(["A", "CASH"], {"a": 0.97, "CASH": 0.03}, 0.05) == (
        [pytest.approx(0.92), 0.0], [1.0, pytest.approx(0.08)])
    for target, band in ((None, 0.1), ({}, 0.1), ({"A": "1", "CASH": 0.0}, 0.1),
                         ({"A": 1.0, "CASH": 0.0}, None), ({"A": 1.0, "CASH": 0.0}, 2),
                         ({"A": 0.5, "a": 0.5, "CASH": 0.0}, 0.1), ({"A": True, "CASH": 0}, 0)):
        with pytest.raises(ValueError):
            target_bounds(["A", "CASH"], target, band)


def test_the_daily_proposal_follows_the_target_mix():
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2024-01-01", periods=500)
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.004, (500, 2)), axis=0)),
        columns=["VTI", "BND"], index=days)
    held = pd.DataFrame({"ticker": ["VTI", "CASH"], "weight": [0.05, 0.95]})
    mix = {"target_weights": {"VTI": 0.05, "BND": 0.08, "CASH": 0.87}, "target_band": 0.02}
    out = daily._allocation_proposal(close, {"positions": held}, mix)
    assert out["assets"] == ["VTI", "BND", "CASH"]
    assert out["outside_target_mix"] and out["act"]
    assert out["w_proposed"][1] >= 0.06 - 1e-9 and out["w_proposed"][2] <= 0.89 + 1e-9
    plain = daily._allocation_proposal(close, {"positions": held}, {})
    assert plain["assets"] == ["VTI", "CASH"] and not plain["target_mix_set"]


def test_the_daily_proposal_goes_back_toward_the_mix_with_a_pull():
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2024-01-01", periods=500)
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.004, (500, 2)), axis=0)),
        columns=["VTI", "BND"], index=days)
    held = pd.DataFrame({"ticker": ["VTI", "CASH"], "weight": [0.05, 0.95]})
    mix = {"target_weights": {"VTI": 0.05, "BND": 0.08, "CASH": 0.87}, "target_band": 0.02}
    bnd = [daily._allocation_proposal(close, {"positions": held}, {**mix, **pull})["w_proposed"][1]
           for pull in ({}, {"target_pull": 0.02}, {"target_pull": 0.2})]
    # Without a pull it buys only to the edge of the band. A month of pull has to beat a
    # one-time trading cost, so a stronger pull goes further toward the 8% target.
    assert bnd[0] == pytest.approx(0.06, abs=1e-7)
    assert bnd[0] < bnd[1] < bnd[2] <= 0.08 + 1e-9, bnd


@pytest.mark.parametrize("pull", [2, 0, -0.1, True, "0.02", float("nan")])
def test_the_daily_proposal_rejects_a_bad_pull(pull):
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2024-01-01", periods=500)
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.004, (500, 2)), axis=0)),
        columns=["VTI", "BND"], index=days)
    held = pd.DataFrame({"ticker": ["VTI", "CASH"], "weight": [0.05, 0.95]})
    mix = {"target_weights": {"VTI": 0.05, "BND": 0.08, "CASH": 0.87}, "target_band": 0.02}
    with pytest.raises(ValueError, match="target_pull"):
        daily._allocation_proposal(close, {"positions": held}, {**mix, "target_pull": pull})


def test_the_daily_proposal_rejects_a_pull_without_a_mix():
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2024-01-01", periods=500)
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.004, (500, 2)), axis=0)),
        columns=["VTI", "BND"], index=days)
    held = pd.DataFrame({"ticker": ["VTI", "CASH"], "weight": [0.05, 0.95]})
    with pytest.raises(ValueError, match="target_pull"):
        daily._allocation_proposal(close, {"positions": held}, {"target_pull": 0.02})


# ---------- cash interest ----------
def test_scoring_counts_the_cash_interest_that_the_forecast_counted(tmp_path):
    days = pd.bdate_range("2026-01-01", periods=60)
    close = pd.DataFrame({"VTI": 100.0}, index=days)
    ledger = PredictionLedger(tmp_path / "ledger.sqlite3")
    ledger.record_portfolio_forecast(
        str(days[0].date()), {"VTI": 0.25, "CASH": 0.75}, [0.0, 0.01], cash_return=0.004)
    ledger.record_portfolio_forecast(
        str(days[1].date()), {"VTI": 0.25, "CASH": 0.75}, [0.0, 0.01])
    assert score_portfolio_forecasts(ledger, close)["realized"].tolist() == [
        pytest.approx(0.003), 0.0]


def test_a_ledger_from_before_cash_interest_still_opens(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    old = PredictionLedger(path)
    old.conn.execute("ALTER TABLE portfolio_forecasts DROP COLUMN cash_return")
    old.conn.commit()
    old.close()
    ledger = PredictionLedger(path)
    ledger.record_portfolio_forecast("2026-01-01", {"CASH": 1.0}, [0.0], cash_return=0.004)
    assert ledger.portfolio_forecasts()["cash_return"].tolist() == [0.004]


# ---------- your own files ----------
def test_your_portfolio_folder_is_yours(monkeypatch, tmp_path):
    monkeypatch.delenv("RFA_PORTFOLIO_DIR", raising=False)
    assert portfolio_file("lots.csv") == Path("portfolio/lots.csv")
    monkeypatch.setenv("RFA_PORTFOLIO_DIR", str(tmp_path))
    assert portfolio_file("lots.csv") == tmp_path / "lots.csv"


def test_git_tracks_nothing_in_the_portfolio_folder():
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    tracked = subprocess.run(["git", "ls-files", "portfolio"], cwd=ROOT, text=True,
                             capture_output=True, check=True).stdout
    assert tracked == ""
    ignored = subprocess.run(["git", "check-ignore", "portfolio/holdings.csv"], cwd=ROOT,
                             capture_output=True, check=False)
    assert ignored.returncode == 0
