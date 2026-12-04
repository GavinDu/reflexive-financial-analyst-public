"""Regression tests for fail-closed allocation and correct OOS timing."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.allocator import cvar_allocate
from reflexive.research.backtest import backtest
from reflexive.research.risk import walk_forward
from rfa.allocate import apply as allocate
from rfa.constrain import apply as constrain
from rfa.gate import apply as gate


def test_sell_restriction_prevents_selling_not_buying():
    R = np.zeros((50, 2))
    mu = np.array([0.0, 0.1])
    prev = np.array([0.8, 0.2])
    no_restriction = cvar_allocate(R, mu, prev, [0, 0], 1.0, [1, 1])
    blocked = cvar_allocate(
        R, mu, prev, [0, 0], 1.0, [1, 1],
        sell_allowed=np.array([False, True]))
    assert no_restriction["w"][0] == pytest.approx(0.0, abs=1e-7)
    assert blocked["w"][0] >= 0.8 - 1e-8


def test_tax_cost_is_charged_on_sales_not_purchases():
    R = np.zeros((50, 2))
    prev = np.array([0.8, 0.2])
    mu = np.array([0.0, 0.1])
    out = cvar_allocate(R, mu, prev, [0, 0], 1.0, [1, 1],
                        sell_cost=[0.25, 0.0])
    assert out["w"][0] == pytest.approx(0.8, abs=1e-7)
    assert out["tax_cost"] == pytest.approx(0.0, abs=1e-7)


def test_solver_receives_hard_bounds_and_validation_does_not_mutate():
    doc = {
        "schema": "rfa/1",
        "book": {"positions": [
            {"ticker": "SPY", "weight": 0.7},
            {"ticker": "CASH", "weight": 0.3},
        ]},
        "policy": {
            "allocation": {"es_budget": 0.2, "mu": [0.05, 0.0],
                           "cost": [0.0, 0.0]},
            "constraints": {"cash_floor": 0.4, "max_weights": {"SPY": 0.6}},
        },
        "scenarios": {"assets": ["SPY", "CASH"],
                      "returns": [[-0.03, 0], [0.01, 0], [0.02, 0]]},
    }
    out = allocate(doc)
    assert out["proposal"]["status"] == "candidate"
    before = list(out["proposal"]["weights"])
    checked = constrain(out)
    assert checked["proposal"]["constraint_status"] == "passed"
    assert checked["proposal"]["weights"] == before
    assert before[1] >= 0.4 - 1e-8


def test_constrain_rejects_modified_weights_without_silent_repair():
    doc = {
        "schema": "rfa/1",
        "policy": {"constraints": {"cash_floor": 0.3}},
        "proposal": {"status": "candidate", "assets": ["SPY", "CASH"],
                     "weights": [0.9, 0.1], "cvar": 0.0},
    }
    out = constrain(doc)
    assert out["proposal"]["status"] == "infeasible"
    assert out["proposal"]["weights"] == [0.9, 0.1]
    assert "hard_weight_limit_breached" in out["proposal"]["reason_codes"]


def test_gate_recomputes_forged_cvar_before_authorizing():
    doc = {
        "schema": "rfa/1",
        "book": {"positions": [
            {"ticker": "SPY", "weight": 0.5},
            {"ticker": "CASH", "weight": 0.5},
        ]},
        "policy": {"allocation": {"es_budget": 0.01}},
        "scenarios": {"assets": ["SPY", "CASH"],
                      "returns": [[-0.2, 0.0], [-0.1, 0.0], [0.01, 0.0]]},
        "proposal": {"status": "candidate", "constraint_status": "passed",
                     "assets": ["SPY", "CASH"], "weights": [0.5, 0.5],
                     "turnover": 0.0, "cvar": 0.0},
    }
    out = gate(doc)["gate"]
    assert not out["act"]
    assert "stale_or_understated_cvar" in out["reason_codes"]
    assert "es_budget_exceeded" in out["reason_codes"]
    assert out["risk_recomputed_from_final_weights"]


def test_eod_signals_never_collect_same_days_returns_and_pay_entry():
    dates = pd.bdate_range("2024-01-01", periods=3)
    close = pd.DataFrame({"SPY": [100.0, 110.0, 121.0]}, index=dates)
    weights = pd.DataFrame({"SPY": [1.0]}, index=dates[:1])
    result = backtest(close, weights, cost_bps=100)
    assert result["returns"].iloc[0] == pytest.approx(0.0)
    # A close-t signal cannot capture the t->t+1 rise. It is entered
    # at t+1 close, pays commission there, and earns t+1->t+2.
    assert result["returns"].iloc[1] == pytest.approx(-0.01)
    assert result["returns"].iloc[2] == pytest.approx(0.10)
    assert result["turnover"].sum() == pytest.approx(1.0)


def test_walkforward_first_oos_day_does_not_take_unexecutable_train_end_return():
    dates = pd.bdate_range("2024-01-01", periods=10)
    close = pd.DataFrame({"SPY": 100 * 1.10 ** np.arange(len(dates))},
                         index=dates)
    def build(c, v, macro=None):
        return c
    def all_in(train):
        return pd.DataFrame({"SPY": 1.0}, index=train.index)
    result = walk_forward(close, build, all_in, train_days=4, test_days=3,
                          cost_bps=100)
    assert result["returns"].iloc[0] == pytest.approx(-0.01, abs=1e-10)
    assert result["returns"].iloc[1] == pytest.approx(0.10, abs=1e-10)
    assert result["execution_clock"] == "first_test_close_after_train_end"
    assert result["n_folds"] == 2


def test_canonical_scenario_cvar_handles_joint_tails():
    from reflexive.research.risk import scenario_cvar_loss
    rows = np.array([[-0.30, 0.0], [0.01, 0.0],
                     [0.02, 0.0], [-0.10, 0.0]])
    weights = np.array([0.5, 0.5])
    measured = scenario_cvar_loss(rows, weights, alpha=0.75)
    assert measured == pytest.approx(0.15, abs=1e-12)
    with pytest.raises(ValueError):
        scenario_cvar_loss(rows, [1.0], alpha=0.95)


def test_forged_constraint_status_cannot_bypass_cash_floor():
    doc = {
        "schema": "rfa/1",
        "book": {"positions": [
            {"ticker": "SPY", "weight": 0.8},
            {"ticker": "CASH", "weight": 0.2},
        ]},
        "policy": {
            "allocation": {"es_budget": 0.20},
            "constraints": {"cash_floor": 0.35},
        },
        "scenarios": {"assets": ["SPY", "CASH"],
                      "returns": [[0.01, 0.0], [-0.02, 0.0],
                                  [0.02, 0.0]]},
        "proposal": {"status": "candidate", "constraint_status": "passed",
                     "assets": ["SPY", "CASH"], "weights": [0.8, 0.2],
                     "cvar": 0.05, "turnover": 0.0},
    }
    result = gate(doc)["gate"]
    assert result["act"] is False
    assert "hard_constraints_rejected_on_recheck" in result["reason_codes"]


def test_llm_research_alpha_cannot_authorize_position_on_calibration_flag_alone():
    doc = {
        "schema": "rfa/1",
        "book": {"positions": [{"ticker": "SPY", "weight": 0.5},
                               {"ticker": "CASH", "weight": 0.5}]},
        "policy": {"allocation": {"es_budget": 0.20}},
        "scenarios": {"assets": ["SPY", "CASH"],
                      "returns": [[0.01, 0.0], [-0.01, 0.0],
                                  [0.0, 0.0]]},
        "calibration": {"calibration_eligible": True},
        "proposal": {"status": "candidate", "constraint_status": "passed",
                     "signal_source": "llm", "assets": ["SPY", "CASH"],
                     "weights": [0.5, 0.5], "cvar": 0.1, "turnover": 0.0},
    }
    result = gate(doc)["gate"]
    assert result["act"] is False
    assert "unapproved_research_alpha" in result["reason_codes"]


def test_self_financing_rebalance_charges_drifted_weight_turnover():
    from reflexive.research.backtest import backtest_from_returns

    idx = pd.bdate_range("2026-01-01", periods=3)
    rets = pd.DataFrame({
        "AAA": [0.20, 0.0, 0.0],
        "BBB": [0.0, 0.0, 0.0],
    }, index=idx)
    targets = pd.DataFrame({"AAA": [0.5] * 3, "BBB": [0.5] * 3}, index=idx)
    daily = backtest_from_returns(rets, targets, cost_bps=100)
    hold = backtest_from_returns(
        rets, targets, cost_bps=100,
        rebalance_flags=pd.Series([True, False, False], index=idx))
    # Initially buy two half-risky sleeves: 100% notional; both pay entry.
    assert daily["turnover"].iloc[0] == pytest.approx(1.0)
    assert hold["turnover"].iloc[1] == pytest.approx(0)
    # After AAA rises, target 50/50 requires an actual nonzero trade.
    assert daily["turnover"].iloc[1] > 0.08
    assert daily["stats"]["total_return"] < hold["stats"]["total_return"]
    assert hold["held_weights"].iloc[1]["AAA"] > 0.54


def test_sparse_targets_trade_only_next_interval():
    from reflexive.research.backtest import backtest
    idx = pd.bdate_range("2026-01-01", periods=5)
    close = pd.DataFrame({"AAA": [100, 110, 121, 133.1, 146.41],
                          "BBB": [100, 100, 100, 100, 100]}, index=idx)
    target = pd.DataFrame({"AAA": [0.5, 0.0], "BBB": [0.5, 1.0]},
                          index=idx[[0, 2]])
    result = backtest(close, target, cost_bps=20)
    turnover = result["turnover"]
    assert turnover.iloc[0] == pytest.approx(0)
    assert turnover.iloc[1] == pytest.approx(1)
    assert turnover.iloc[2] == pytest.approx(0)
    assert turnover.iloc[3] > 0.9
    assert turnover.iloc[4] == pytest.approx(0)


def test_backtest_rejects_ambiguous_session_alignment_and_leverage():
    from reflexive.research.backtest import backtest, backtest_from_returns

    idx = pd.date_range("2026-01-01", periods=3)
    prices = pd.DataFrame({"AAA": [1, 2, 3]}, index=idx)
    wrong = pd.DataFrame({"AAA": [1]}, index=[idx[-1] + pd.Timedelta(days=1)])
    with pytest.raises(ValueError, match="align exactly"):
        backtest(prices, wrong)
    with pytest.raises(ValueError, match="leveraged"):
        backtest_from_returns(
            prices.pct_change().fillna(0),
            pd.DataFrame({"AAA": [1.1] * 3}, index=idx))


def test_short_strategy_uses_collateral_and_pays_borrow_funding():
    from reflexive.research.backtest import backtest_from_returns

    idx = pd.bdate_range("2026-03-02", periods=3)
    rets = pd.DataFrame({"SPY": [0.01, -0.02, 0.0]}, index=idx)
    short = pd.DataFrame({"SPY": [-1.0] * 3}, index=idx)
    flags = pd.Series([True, False, False], index=idx)
    free = backtest_from_returns(rets, short, cost_bps=0,
                                 rebalance_flags=flags, borrow_bps=0)
    funded = backtest_from_returns(rets, short, cost_bps=0,
                                   rebalance_flags=flags, borrow_bps=400)
    assert free["returns"].iloc[0] == pytest.approx(-0.01)
    assert free["turnover"].sum() == pytest.approx(1)
    assert funded["stats"]["total_return"] < free["stats"]["total_return"]
    assert not any(funded["returns"].isna())


@pytest.mark.parametrize("weights", [
    {"SPY": 0.5, "GLD": 0.5},
    {"SPY": -0.5, "GLD": 0.5},
    {"SPY": 0.0, "GLD": 0.0},
])
def test_self_financing_cash_and_gross_conservation_without_moves(weights):
    from reflexive.research.backtest import backtest_from_returns

    dates = pd.bdate_range("2026-01-01", periods=10)
    asset_ret = pd.DataFrame({"SPY": [0.0] * 10, "GLD": [0.0] * 10},
                             index=dates)
    target = pd.DataFrame([weights] * 10, index=dates)
    res = backtest_from_returns(asset_ret, target, cost_bps=0)
    assert np.allclose(res["equity"], 1.0)
    assert np.allclose(res["returns"], 0.0)
    assert res["turnover"].iloc[0] == pytest.approx(
        sum(abs(v) for v in weights.values()))
    assert res["turnover"].iloc[1:].max() == pytest.approx(0.0)


def test_explicit_cash_column_earns_yield_once_and_notional_is_conserved():
    from reflexive.research.backtest import backtest_from_returns

    dates = pd.bdate_range("2026-01-02", periods=5)
    r = pd.DataFrame({"SPY": [0.0] * 5, "CASH": [0.0] * 5}, index=dates)
    target = pd.DataFrame({"SPY": [0.5] * 5,
                           "CASH": [0.5] * 5}, index=dates)
    flags = pd.Series([True, False, False, False, False], index=dates)
    annual_yield = 0.10
    daily_yield = (1 + annual_yield) ** (1 / 252) - 1
    actual = backtest_from_returns(
        r, target, cost_bps=100, risk_free=annual_yield,
        rebalance_flags=flags)
    # Charge entry for SPY only, not CASH. Then earn one-day cash
    # funding on the half notional after the actual entry expense.
    assert actual["turnover"].iloc[0] == pytest.approx(0.5)
    nav_post_cost = 1 - 0.5 * 100 / 10000
    assert actual["returns"].iloc[0] == pytest.approx(
        nav_post_cost * (1 + 0.5 * daily_yield) - 1)
    assert actual["turnover"].iloc[1:].sum() == pytest.approx(0)
    assert (actual["equity"].diff().dropna() >= -1e-12).all()


def test_full_cash_target_matches_residual_cash_compounding():
    from reflexive.research.backtest import backtest_from_returns

    dates = pd.bdate_range("2026-01-02", periods=4)
    with_cash = pd.DataFrame({"SPY": [0.0] * 4,
                              "CASH": [0.0] * 4}, index=dates)
    full_cash = pd.DataFrame({"SPY": [0.0] * 4,
                              "CASH": [1.0] * 4}, index=dates)
    residual_cash = pd.DataFrame({"SPY": [0.0] * 4,
                                  "CASH": [0.0] * 4}, index=dates)
    funded = backtest_from_returns(with_cash, full_cash, cost_bps=5,
                                   risk_free=0.10)
    residual = backtest_from_returns(with_cash, residual_cash, cost_bps=5,
                                     risk_free=0.10)
    pd.testing.assert_series_equal(
        funded["equity"], residual["equity"], check_exact=False,
        atol=1e-12, rtol=1e-12)
    assert funded["turnover"].sum() == pytest.approx(0)
    contaminated = with_cash.copy()
    contaminated["CASH"] = 0.01
    with pytest.raises(ValueError, match="CASH price returns must be zero"):
        backtest_from_returns(contaminated, full_cash, risk_free=0.10)



def test_next_close_entry_cannot_harvest_giant_overnight_gap():
    dates = pd.bdate_range("2026-01-05", periods=4)
    close = pd.DataFrame({"SPY": [100.0, 200.0, 220.0, 242.0]}, index=dates)
    signal = pd.DataFrame({"SPY": [1.0]}, index=dates[:1])
    out = backtest(close, signal, cost_bps=0)
    assert out["returns"].tolist() == pytest.approx([0, 0, 0.10, 0.10])
    assert out["held_weights"]["SPY"].iloc[0] == pytest.approx(0)
    assert out["held_weights"]["SPY"].iloc[1] == pytest.approx(1)
    assert "interval_end" in out["execution_assumptions"]


def test_next_close_exit_receives_prior_holding_return_then_pays_cost():
    dates = pd.bdate_range("2026-01-05", periods=4)
    close = pd.DataFrame({"SPY": [100, 200, 210, 420]}, index=dates)
    signals = pd.DataFrame({"SPY": [1.0, 0.0]}, index=dates[:2])
    out = backtest(close, signals, cost_bps=100)
    # Enter after the first double, then exit at the end of the +5% bar.
    assert out["returns"].iloc[1] == pytest.approx(-0.01)
    assert out["returns"].iloc[2] == pytest.approx(1.05 * 0.99 - 1)
    assert out["returns"].iloc[3] == pytest.approx(0.0)
    assert out["turnover"].sum() == pytest.approx(2.0)


def test_return_engine_execution_clock_is_explicit_and_distinguishes_start_end():
    from reflexive.research.backtest import backtest_from_returns

    idx = pd.bdate_range("2026-01-05", periods=3)
    rets = pd.DataFrame({"SPY": [0, 0.8, 0.05]}, index=idx)
    weights = pd.DataFrame({"SPY": [0, 1, 1]}, index=idx)
    flags = pd.Series([False, True, False], index=idx)
    start = backtest_from_returns(
        rets, weights, cost_bps=0, rebalance_flags=flags,
        rebalance_at="interval_start")
    end = backtest_from_returns(
        rets, weights, cost_bps=0, rebalance_flags=flags,
        rebalance_at="interval_end")
    assert start["returns"].tolist() == pytest.approx([0, 0.8, 0.05])
    assert end["returns"].tolist() == pytest.approx([0, 0, 0.05])
    with pytest.raises(ValueError, match="execution clock"):
        backtest_from_returns(rets, weights, rebalance_at="unreviewed")


def test_end_of_interval_cash_yield_has_no_phantom_pre_first_close_period():
    from reflexive.research.backtest import backtest_from_returns

    idx = pd.bdate_range("2026-01-05", periods=3)
    rets = pd.DataFrame({"CASH": [0, 0, 0]}, index=idx)
    weights = pd.DataFrame({"CASH": [1, 1, 1]}, index=idx)
    out = backtest_from_returns(rets, weights, risk_free=0.05,
                                rebalance_at="interval_end")
    assert out["returns"].iloc[0] == pytest.approx(0.0)
    assert out["returns"].iloc[1] == pytest.approx(1.05 ** (1 / 252) - 1)


def test_challenger_initial_capital_is_high_watermark_for_every_risk_report():
    from reflexive.research.backtest import backtest_from_returns
    from reflexive.research.risk import risk_report

    idx = pd.bdate_range("2026-01-05", periods=3)
    adverse = pd.Series([-0.50, 0.0, 0.0], index=idx)
    risk = risk_report(adverse)
    assert risk["max_drawdown"] == pytest.approx(-0.50)
    assert risk["max_dd_duration_days"] == 1
    assert risk["ulcer_index_pct"] == pytest.approx(50.0)

    # Lower-level engine supports explicitly actionable interval-start
    # allocations: losing immediately must be visible to the risk gate.
    rets = pd.DataFrame({"SPY": adverse}, index=idx)
    weights = pd.DataFrame({"SPY": [1.0] * 3}, index=idx)
    out = backtest_from_returns(rets, weights, cost_bps=0)
    assert out["stats"]["max_drawdown"] == pytest.approx(-0.50)
    assert out["drawdown"].iloc[0] == pytest.approx(-0.50)


def test_challenger_first_drawdown_uses_earlier_peak_or_initial_nav():
    from reflexive.research.risk import risk_report

    # First peak reached on day 1, deepest loss is one interval later.
    r = pd.Series([0.1, -0.5, 0.02])
    result = risk_report(r)
    assert result["max_drawdown"] == pytest.approx(-0.50)
    assert result["max_dd_duration_days"] == 1
    # When no observed value exceeds the starting NAV, peak is t=-1.
    previous_peak = risk_report(pd.Series([-0.1, -0.5, 0.02]))
    assert previous_peak["max_drawdown"] == pytest.approx(-0.55)
    assert previous_peak["max_dd_duration_days"] == 2


@pytest.mark.parametrize("bad", [
    [0.01, float("nan"), -0.8],
    [0.01, float("inf"), 0.03],
    [0.01, -1.2, 0.03],
])
def test_missing_or_nonfinite_returns_never_disappear_from_risk_gate(bad):
    from reflexive.research.risk import risk_report

    with pytest.raises(ValueError, match="complete finite realizable"):
        risk_report(pd.Series(bad))


def test_nonfinite_cvar_arithmetic_cannot_bypass_risk_budget():
    from reflexive.research.risk import scenario_cvar_loss

    # Every matrix element is finite; interpolation between extremely
    # different finite tails can still overflow to +/-infinity or NaN.
    extremes = np.array([[-1e308], [1e308]], dtype=float)
    with pytest.raises(ValueError, match="CVaR|nonfinite"):
        scenario_cvar_loss(extremes, np.array([1.0]))

    doc = {
        "schema": "rfa/1",
        "book": {"positions": [{"ticker": "SPY", "weight": 1.0}]},
        "policy": {"allocation": {"es_budget": 0.05}},
        "scenarios": {"assets": ["SPY"], "returns": extremes.tolist(),
                      "historical_count": 2},
        "proposal": {"status": "candidate", "constraint_status": "passed",
                     "assets": ["SPY"], "weights": [1.0],
                     "cvar": 0.0, "turnover": 0.0},
    }
    checked = gate(doc)["gate"]
    assert checked["act"] is False
    assert "invalid_or_missing_risk_scenarios" in checked["reason_codes"]
    assert checked["cvar"] is None


@pytest.mark.parametrize("patch,reason", [
    ({"policy": {"gate": {"turnover_cap": float("nan")}}},
     "invalid_turnover_cap"),
    ({"policy": {"gate": {"turnover_cap": float("inf")}}},
     "invalid_turnover_cap"),
    ({"policy": {"gate": {"no_trade_band": float("nan")}}},
     "invalid_no_trade_band"),
    ({"proposal": {"turnover": float("nan")}},
     "stale_or_understated_turnover"),
    ({"book": {"positions": [{"ticker": "SPY", "weight": float("nan")}]}},
     "invalid_or_missing_risk_scenarios"),
])
def test_nonfinite_policy_or_book_cannot_fail_open(patch, reason):
    doc = {
        "schema": "rfa/1",
        "book": {"positions": [{"ticker": "SPY", "weight": 1.0}]},
        "policy": {"allocation": {"es_budget": 0.05}, "gate": {}},
        "scenarios": {"assets": ["SPY"], "returns": [[0.0]] * 40,
                      "historical_count": 40},
        "proposal": {"status": "candidate", "constraint_status": "passed",
                     "assets": ["SPY"], "weights": [1.0],
                     "cvar": 0.0, "turnover": 0.0},
    }
    from copy import deepcopy

    modified = deepcopy(doc)
    for section, entries in patch.items():
        if section == "policy":
            modified["policy"]["gate"].update(entries["gate"])
        elif section == "proposal":
            modified["proposal"].update(entries)
        else:
            modified[section] = entries
    result = gate(modified)["gate"]
    assert result["act"] is False
    assert reason in result["reason_codes"]



def _book_universe_document(*, assets=None, prior=None, floor=0.0):
    names = assets or ["SPY", "CASH"]
    book = prior if prior is not None else [
        {"ticker": "SPY", "weight": 0.7},
        {"ticker": "CASH", "weight": 0.3},
    ]
    return {
        "schema": "rfa/1",
        "book": {"positions": book},
        "policy": {"allocation": {"es_budget": 0.20, "mu": [0.0] * len(names)},
                   "constraints": {"cash_floor": floor}},
        "strategic": {"assets": names, "mu": [0.0] * len(names)},
        "scenarios": {"assets": names,
                      "returns": [[0.0] * len(names) for _ in range(60)],
                      "historical_count": 60},
        "proposal": {"status": "candidate", "constraint_status": "passed",
                     "assets": names, "weights": [0.7, 0.3],
                     "cvar": 0.0, "turnover": 0.0},
    }


def test_challenger_missing_book_cannot_turn_final_risky_asset_into_cash():
    doc = _book_universe_document(
        assets=["SPY", "BTC"], prior=[], floor=0.0)
    assert allocate(doc)["proposal"]["reason_code"] == (
        "incomplete_or_unreconciled_prior_book")
    out = gate(doc)["gate"]
    assert out["act"] is False
    assert "invalid_or_missing_risk_scenarios" in out["reason_codes"]
    assert out["turnover"] is None


def test_challenger_out_of_universe_holding_cannot_vanish_from_turnover():
    doc = _book_universe_document(prior=[
        {"ticker": "SPY", "weight": 0.5},
        {"ticker": "CASH", "weight": 0.2},
        {"ticker": "TLT", "weight": 0.3},
    ])
    proposal = allocate(doc)["proposal"]
    assert proposal["status"] == "not_ready"
    assert proposal["reason_code"] == "incomplete_or_unreconciled_prior_book"
    result = gate(doc)["gate"]
    assert not result["act"]
    assert result["turnover"] is None
    assert "invalid_or_missing_risk_scenarios" in result["reason_codes"]


@pytest.mark.parametrize("prior", [
    [{"ticker": "SPY", "weight": 0.5}, {"ticker": "CASH", "weight": 0.1}],
    [{"ticker": "SPY", "weight": float("nan")}, {"ticker": "CASH", "weight": 0.3}],
    [{"ticker": "SPY", "weight": 0.7}, {"ticker": "SPY", "weight": 0.3}],
    [{"ticker": "SPY", "weight": "0.7"}, {"ticker": "CASH", "weight": 0.3}],
    [{"ticker": "SPY", "weight": 0.7}, {"ticker": "CASH", "weight": None}],
])
def test_challenger_incomplete_book_forbidden_for_any_downstream_risk(prior):
    doc = _book_universe_document(prior=prior)
    assert allocate(doc)["proposal"]["status"] == "not_ready"
    assert not gate(doc)["gate"]["act"]


def test_challenger_mismatched_scenario_columns_block_before_optimization():
    doc = _book_universe_document()
    doc["scenarios"]["assets"] = ["CASH", "SPY"]
    assert allocate(doc)["proposal"]["reason_code"] == (
        "scenario_asset_order_mismatch")


def test_challenger_positive_cash_floor_requires_explicit_cash_asset():
    doc = _book_universe_document(
        assets=["SPY", "GLD"], prior=[
            {"ticker": "SPY", "weight": 0.7},
            {"ticker": "GLD", "weight": 0.3},
        ], floor=0.25)
    assert "omitted_cash_floor_asset" in constrain(doc)["proposal"]["reason_codes"]
    assert allocate(doc)["proposal"]["status"] != "candidate"
    assert not gate(doc)["gate"]["act"]


def test_challenger_explicit_floor_for_asset_outside_universe_fails():
    doc = _book_universe_document()
    doc["policy"]["constraints"]["min_weights"] = {"TLT": 0.1}
    result = constrain(doc)["proposal"]
    assert result["status"] == "infeasible"
    assert "omitted_hard_floor_asset" in result["reason_codes"]
    assert not gate(doc)["gate"]["act"]



@pytest.mark.parametrize("scenario_metadata", [
    {"historical_count": None},
    {"historical_count": "60"},
    {"historical_count": True},
    {"historical_count": 0},
    {"historical_count": -1},
    {"historical_count": 61},
    {"historical_count": 58},
    {"historical_count": 58, "stress_count": 3},
    {"historical_count": 58, "stress_count": False},
    {"historical_count": 60, "stress_count": -1},
])
def test_risk_gate_missing_or_contradictory_scenario_coverage_fails_closed(scenario_metadata):
    from copy import deepcopy

    doc = _book_universe_document()
    assert gate(doc)["gate"]["act"] is True  # synthetic consistency only
    invalid = deepcopy(doc)
    invalid["scenarios"].pop("historical_count", None)
    invalid["scenarios"].update(scenario_metadata)
    result = gate(invalid)["gate"]
    assert result["act"] is False
    assert "inconsistent_historical_scenario_coverage" in result["reason_codes"]


def test_risk_gate_counts_real_and_stress_scenario_rows_without_relabeling():
    doc = _book_universe_document()
    doc["scenarios"]["historical_count"] = 58
    doc["scenarios"]["stress_count"] = 2
    out = gate(doc)["gate"]
    assert "inconsistent_historical_scenario_coverage" not in out["reason_codes"]
    assert out["act"] is True  # does NOT prove historical source truth
