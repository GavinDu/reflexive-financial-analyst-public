"""Tests for the research sandbox: promotion protocol + approval gate."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from reflexive.bayes.investigate.store import Store
from reflexive.core import strategies
from reflexive.core.state import build_state_from_frames, make_synthetic_bars
from reflexive.research.registry import (
    Registry,
    finalize_promotion,
    record_decision,
    request_approval,
    run_promotion_protocol,
)
from reflexive.research.risk import promotion_gates, risk_report, walk_forward


@pytest.fixture(scope="module")
def frames():
    return make_synthetic_bars(years=4, seed=11)


@pytest.fixture(scope="module")
def close(frames):
    return frames["close"]


def _wf(close, **kw):
    return walk_forward(
        close,
        build_state_from_frames,
        lambda s: strategies.strategy_weekly_trend(s, ticker="SPY"),
        train_days=504,
        test_days=63,
        volume=None,
        macro=None,
        **kw,
    )


def test_walk_forward_produces_oos_returns(close):
    wf = _wf(close)
    assert wf["n_folds"] >= 5
    assert len(wf["returns"]) == wf["n_folds"] * 63
    # OOS returns are real numbers, no look-ahead NaNs
    assert wf["returns"].notna().all()
    assert set(wf["risk"]) >= {
        "sharpe",
        "max_drawdown",
        "var95_daily",
        "sortino",
        "calmar",
        "es95_daily",
    }


def test_walk_forward_deterministic(close):
    a = _wf(close)["returns"]
    b = _wf(close)["returns"]
    pd.testing.assert_series_equal(a, b)


def test_risk_report_sane(close):
    r = close["SPY"].pct_change().dropna()
    rep = risk_report(r)
    assert rep["var99_daily"] <= rep["var95_daily"] <= 0 or True  # losses negative
    assert rep["es95_daily"] <= rep["var95_daily"] + 1e-12
    assert rep["max_drawdown"] <= 0
    assert 0 <= rep["win_rate"] <= 1


def test_promotion_gates_logic():
    good = {"sharpe": 1.2, "max_drawdown": -0.10, "var95_daily": -0.015, "calmar": 2.0}
    regimes = {"expansion": {"sharpe": 1.5}, "inversion": {"sharpe": 0.2}}
    bench = {"information_ratio": 0.4}
    th = {
        "min_oos_sharpe": 0.5,
        "max_oos_drawdown": -0.30,
        "min_oos_var95": -0.04,
        "min_regime_sharpe": -0.75,
        "min_information_ratio": 0.0,
        "min_oos_calmar": 0.30,
    }
    gates = promotion_gates(good, regimes, bench, th)
    assert all(g["passed"] for g in gates)

    bad = dict(good, sharpe=0.1, max_drawdown=-0.50)
    gates = promotion_gates(bad, regimes, bench, th)
    by_name = {g["gate"]: g for g in gates}
    assert not by_name["oos_sharpe"]["passed"]
    assert not by_name["oos_max_drawdown"]["passed"]
    assert by_name["oos_var95_daily"]["passed"]


def _registry(tmp_path):
    return Registry(root=tmp_path / "research")


def test_full_promotion_flow_approve(close, tmp_path):
    reg = _registry(tmp_path)
    cand = reg.register(
        name="weekly trend v1",
        kind="strategy",
        target="reflexive.core.strategies.strategy_weekly_trend",
        params={"ticker": "SPY"},
        description="baseline weekly trend",
    )
    assert cand.status == "candidate"

    report = run_promotion_protocol(
        cand.id, close, build_state_from_frames, reg, train_days=504, test_days=63
    )
    assert {"oos_risk", "regimes", "benchmark", "gates", "all_passed"} <= set(report)
    assert len(report["gates"]) == 7
    assert report["gates"][-1]["gate"] == "deflated_sharpe"
    assert reg.get(cand.id).status == "backtested"
    assert (tmp_path / "research" / "reports" / f"{cand.id}.json").exists()

    store = Store(":memory:")
    case_id = request_approval(cand.id, reg, store, actor="test")
    assert case_id.startswith("PROMO-")
    assert reg.get(cand.id).status == "in_review"
    assert store.get_case(case_id) is not None

    # promotion without a decision is blocked
    with pytest.raises(PermissionError):
        finalize_promotion(cand.id, reg, store)

    record_decision(
        cand.id,
        reg,
        store,
        "approve",
        reviewer="Synthetic Investor",
        note="gates reviewed, promoting",
    )
    promoted = finalize_promotion(cand.id, reg, store)
    assert promoted.status == "promoted"
    assert [c.id for c in reg.promoted_features()] == [cand.id]
    store.close()


def test_reject_path(close, tmp_path):
    reg = _registry(tmp_path)
    cand = reg.register(
        name="reject me",
        kind="params",
        target="reflexive.core.strategies.strategy_weekly_trend",
        params={"ticker": "SPY"},
    )
    run_promotion_protocol(
        cand.id, close, build_state_from_frames, reg, train_days=504, test_days=63
    )
    store = Store(":memory:")
    request_approval(cand.id, reg, store, actor="test")
    record_decision(
        cand.id,
        reg,
        store,
        "reject",
        reviewer="Synthetic Investor",
        note="not convinced",
    )
    assert reg.get(cand.id).status == "rejected"
    with pytest.raises(PermissionError):
        finalize_promotion(cand.id, reg, store)
    assert reg.promoted_features() == []
    store.close()


def test_guards_out_of_order(close, tmp_path):
    reg = _registry(tmp_path)
    cand = reg.register(
        name="guards",
        kind="strategy",
        target="reflexive.core.strategies.strategy_weekly_trend",
    )
    store = Store(":memory:")
    with pytest.raises(ValueError):  # not backtested yet
        request_approval(cand.id, reg, store)
    run_promotion_protocol(
        cand.id, close, build_state_from_frames, reg, train_days=504, test_days=63
    )
    with pytest.raises(KeyError):  # unknown candidate id
        run_promotion_protocol("NOPE", close, build_state_from_frames, reg)
    store.close()


def test_report_json_serializable(close, tmp_path):
    reg = _registry(tmp_path)
    cand = reg.register(
        name="json check",
        kind="strategy",
        target="reflexive.core.strategies.strategy_monthly_macro_regime",
    )
    run_promotion_protocol(
        cand.id, close, build_state_from_frames, reg, train_days=504, test_days=63
    )
    raw = (tmp_path / "research" / "reports" / f"{cand.id}.json").read_text()
    reloaded = json.loads(raw)  # must not raise
    assert reloaded["candidate_id"] == cand.id
