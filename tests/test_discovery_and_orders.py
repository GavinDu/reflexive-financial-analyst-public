"""Point-in-time, event-lifecycle, and fail-closed paper execution tests."""

from __future__ import annotations

import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from reflexive.platform.jobs.anomaly_scan import scan
from reflexive.research.discovery import AnomalyStore, detect_anomalies
from reflexive.research.discovery.news import detect_news_events
from reflexive.research.execution import propose_levels
from reflexive.research.execution.ladder import InvalidTouchHistoryError
from rfa.brief import apply as brief_apply
from rfa.execution_gate import apply as execution_gate_apply
from rfa.orders import apply as orders_apply

ROOT = Path(__file__).resolve().parents[1]


def _close():
    rng = np.random.default_rng(4)
    ts = pd.date_range("2026-10-01", periods=82, freq="h", tz="UTC")
    sp = 100 * np.cumprod(1 + rng.normal(0, 0.0008, len(ts)))
    gold = 200 * np.cumprod(1 + rng.normal(0, 0.0008, len(ts)))
    gold[-1] *= 0.85
    return pd.DataFrame({"SPY": sp, "GLD": gold}, index=ts)


def _doc():
    return {
        "schema": "rfa/1",
        "asof": "2026-11-06T15:00:00+00:00",
        "book": {
            "asof": "2026-11-06T14:55:00+00:00",
            "total_market_value": 10000,
            "positions": [
                {"ticker": "SPY", "quantity": 60, "market_value": 6000, "weight": 0.6},
                {"ticker": "GLD", "quantity": 10, "market_value": 2000, "weight": 0.2},
                {"ticker": "CASH", "market_value": 2000, "weight": 0.2},
            ],
        },
        "policy": {
            "allocation": {"es_budget": 0.10, "alpha": 0.95},
            "gate": {"halt_new_risk": False},
            "final_target_risk": {
                "min_cash_weight": 0.10,
                "max_single_risky_weight": 0.8,
                "max_gross_leverage": 1.0,
                "max_scenario_cvar_loss": 0.10,
                "tail_confidence": 0.95,
                "max_quote_age_seconds": 900,
                "min_scenarios": 20,
            },
            "constraints": {"cash_floor": 0.10},
            "execution": {"max_quote_age_seconds": 900, "min_trade_notional": 25},
        },
        "scenarios": {
            "assets": ["SPY", "GLD", "CASH"],
            "returns": [[-0.03, -0.02, 0.0] for _ in range(3)]
            + [[0.01, 0.01, 0.0] for _ in range(37)],
        },
        "proposal": {
            "status": "candidate",
            "assets": ["SPY", "GLD", "CASH"],
            "weights": [0.5, 0.3, 0.2],
        },
        "gate": {"act": True},
        "quotes": {
            "SPY": {"bid": 99.95, "ask": 100.05, "asof": "2026-11-06T14:59:00Z"},
            "GLD": {"bid": 199.95, "ask": 200.05, "asof": "2026-11-06T14:59:00Z"},
        },
    }


def test_price_anomaly_is_point_in_time_and_relative():
    frame = _close()
    result = detect_anomalies(frame, asof=frame.index[-1].isoformat(), threshold=4)
    assert any(x["asset"] == "GLD" and x["robust_z"] < -4 for x in result)
    pre = detect_anomalies(frame, asof=frame.index[-2].isoformat(), threshold=4)
    assert not any(x["event_id"] == r["event_id"] for x in pre for r in result)
    assert all(x["first_observed_at"] <= x["detected_at"] for x in result)


def test_news_cluster_does_not_claim_independent_confirmation():
    news = [
        {
            "published_at": "2026-11-06T10:00:00Z",
            "fetched_at": "2026-11-06T10:00:00Z",
            "headline": "Regulator delays new data center construction permits",
            "entities": ["GLD"],
            "source": "Wire",
            "dedup_key": "one",
            "severity": 0.8,
        },
        {
            "published_at": "2026-11-06T10:01:00Z",
            "fetched_at": "2026-11-06T10:01:00Z",
            "headline": "Regulator delays new data center construction permits",
            "entities": ["GLD"],
            "source": "Copy",
            "dedup_key": "two",
            "severity": 0.8,
        },
        {
            "published_at": "2026-11-06T16:01:00Z",
            "headline": "Other future story",
            "source": "Wire",
            "dedup_key": "future",
        },
    ]
    result = detect_news_events(news, asof="2026-11-06T15:00:00Z")
    assert len(result) == 1
    assert result[0]["report_count"] == 2
    assert "not_independent_confirmation" in result[0]["interpretation"]


def test_store_idempotence_and_reviewed_transition(tmp_path):
    frame = _close()
    db = tmp_path / "events.sqlite3"
    a = scan(frame, asof=frame.index[-1].isoformat(), store_path=str(db), threshold=4)
    assert a["events"]
    eid = a["events"][0]["event_id"]
    store = AnomalyStore(db)
    store.transition(eid, "investigating", reason="human accepted for investigation")
    with pytest.raises(ValueError):
        store.transition(eid, "resolved", reason="")
    store.close()
    b = scan(frame, asof=frame.index[-1].isoformat(), store_path=str(db), threshold=4)
    assert (
        next(e for e in b["events"] if e["event_id"] == eid)["status"]
        == "investigating"
    )
    store = AnomalyStore(db)
    assert store.conn.execute("SELECT COUNT(*) FROM anomaly_events").fetchone()[
        0
    ] == len(a["events"])
    assert (
        store.conn.execute("SELECT COUNT(*) FROM anomaly_audit").fetchone()[0]
        == len(a["events"]) + 1
    )
    store.close()


def test_limit_ladder_conserves_quantities_and_marks_probabilities():
    levels, method = propose_levels(
        symbol="GLD",
        side="BUY",
        quantity=12,
        bid=99.9,
        ask=100.1,
        historical_returns=[-0.002, 0.003] * 40,
    )
    assert method == "empirical_touch_scenarios_uncalibrated"
    assert sum(x["quantity"] for x in levels) == 12
    assert all(x["estimated_fill_probability"] is None for x in levels)
    assert all(
        a["limit_price"] > b["limit_price"] for a, b in itertools.pairwise(levels)
    )
    assert all(0 <= x["estimated_touch_probability"] <= 1 for x in levels)


def test_orders_separate_strategic_risk_and_reserve_cash():
    doc = _doc()
    result = execution_gate_apply(orders_apply(doc))
    plan = result["order_plan"]
    assert plan["status"] == "candidate_paper_only"
    assert {x["side"] for x in plan["orders"]} == {"BUY", "SELL"}
    assert plan["reserved_buy_notional"] <= 1000
    assert result["execution_gate"]["paper_plan_valid"]
    assert result["execution_gate"]["broker_execution_allowed"] is False
    brief = brief_apply(result)["brief"]["text"]
    assert "Paper-only limit-order plan" in brief
    assert "No live broker orders" in brief


def test_missing_ownership_quote_or_cannot_sell_fails_closed():
    doc = _doc()
    doc["book"]["positions"][0]["quantity"] = None
    doc["quotes"]["GLD"]["asof"] = "2026-11-01T14:59:00Z"
    result = execution_gate_apply(orders_apply(doc))
    assert not result["execution_gate"]["paper_plan_valid"]
    assert not result["order_plan"]["orders"]
    assert (
        result["order_plan"]["reason_code"]
        == "independent_final_target_gate_did_not_pass"
    )
    assert "stale_or_future_quote" in result["order_plan"]["gate_reason_codes"]


def test_cash_reservation_and_partial_fill_guard():
    doc = _doc()
    doc["book"]["positions"][2]["market_value"] = 0
    result = orders_apply(doc)
    assert not any(o["side"] == "BUY" for o in result["order_plan"]["orders"])
    assert (
        result["order_plan"]["reason_code"]
        == "independent_final_target_gate_did_not_pass"
    )
    assert (
        "missing_or_invalid_final_target_evidence"
        in result["order_plan"]["gate_reason_codes"]
    )
    out = execution_gate_apply(orders_apply(_doc()))
    out["order_plan"]["orders"].append({**out["order_plan"]["orders"][0]})
    assert (
        "duplicate_order_id"
        in execution_gate_apply(out)["execution_gate"]["reason_codes"]
    )


def test_cli_stages_do_not_mutate_other_keys(tmp_path):
    quote_path = tmp_path / "quotes.json"
    quote_path.write_text(json.dumps(_doc()["quotes"]))
    doc = _doc()
    del doc["quotes"]
    first = subprocess.run(
        [sys.executable, "scripts/rfa-orders", "--quotes", str(quote_path)],
        cwd=ROOT,
        input=json.dumps(doc),
        text=True,
        capture_output=True,
        check=True,
    )
    second = subprocess.run(
        [sys.executable, "scripts/rfa-execution-gate"],
        cwd=ROOT,
        input=first.stdout,
        text=True,
        capture_output=True,
        check=True,
    )
    result = json.loads(second.stdout)
    assert result["execution_gate"]["paper_plan_valid"]
    assert result["proposal"] == doc["proposal"]


def test_open_orders_prevent_double_submission_and_reserve_cash():
    doc = _doc()
    doc["open_orders"] = [
        {"symbol": "GLD", "side": "BUY", "remaining_quantity": 2, "limit_price": 190.0}
    ]
    out = orders_apply(doc)
    assert any(
        x["reason_code"] == "open_order_requires_reconciliation"
        for x in out["order_plan"]["blocked"]
    )
    assert not any(o["symbol"] == "GLD" for o in out["order_plan"]["orders"])
    assert out["order_plan"]["remaining_free_cash"] == 620.0


def test_online_scan_script_offline_replay(tmp_path):
    csv = tmp_path / "prices.csv"
    db = tmp_path / "scan.sqlite3"
    _close().to_csv(csv)
    run = subprocess.run(
        [
            sys.executable,
            "scripts/rfa-anomaly-scan",
            "--prices",
            str(csv),
            "--db",
            str(db),
            "--threshold",
            "4",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(run.stdout)
    assert result["count"] >= 1
    assert db.exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_spread_bps", float("nan")),
        ("max_spread_bps", float("inf")),
        ("max_spread_bps", float("-inf")),
        ("max_spread_bps", True),
        ("max_spread_bps", "100"),
        ("max_spread_bps", 0),
        ("max_spread_bps", 1001),
        ("max_spread_bps", 1e308),
        ("max_book_age_hours", float("nan")),
        ("max_book_age_hours", float("inf")),
        ("max_book_age_hours", -1),
        ("max_book_age_hours", 73),
        ("max_book_age_hours", 1e308),
        ("min_trade_notional", float("nan")),
        ("min_trade_notional", float("inf")),
        ("min_trade_notional", False),
        ("max_quote_age_seconds", True),
        ("max_quote_age_seconds", 900.5),
        ("max_quote_age_seconds", "900"),
        ("max_quote_age_seconds", 0),
        ("max_quote_age_seconds", 86401),
    ],
)
def test_paper_ladder_rejects_nonfinite_or_coercive_policy(field, value):
    """Infinity and coercive thresholds must never weaken paper quote screens."""
    from copy import deepcopy

    doc = _doc()
    doc["policy"]["execution"][field] = value
    original = deepcopy(doc)
    out = orders_apply(doc)
    assert (
        doc == original
        or field in ("max_spread_bps", "max_book_age_hours", "min_trade_notional")
        and str(doc) == str(original)
    )
    assert out["order_plan"]["orders"] == []
    assert out["order_plan"]["status"] == "not_ready"
    assert out["order_plan"]["reason_code"] == "missing_or_invalid_execution_policy"
    assert out["broker_execution_allowed"] is False
    assert not execution_gate_apply(out)["execution_gate"]["paper_plan_valid"]


@pytest.mark.parametrize(
    "pending",
    [
        {
            "symbol": "GLD",
            "side": "BUY",
            "remaining_quantity": float("nan"),
            "limit_price": 190,
        },
        {
            "symbol": "GLD",
            "side": "BUY",
            "remaining_quantity": 1,
            "limit_price": float("inf"),
        },
        {
            "symbol": "GLD",
            "side": "BUY",
            "remaining_quantity": 1,
            "limit_price": float("nan"),
        },
        {
            "symbol": "GLD",
            "side": "BUY",
            "remaining_quantity": True,
            "limit_price": 190,
        },
        {"symbol": "GLD", "side": "BUY", "remaining_quantity": "1", "limit_price": 190},
        {"symbol": "GLD", "side": "BUY", "remaining_quantity": -1, "limit_price": 190},
        {"symbol": "", "side": "BUY", "remaining_quantity": 1, "limit_price": 190},
        {
            "symbol": {"symbol": "GLD"},
            "side": "BUY",
            "remaining_quantity": 1,
            "limit_price": 190,
        },
        {"symbol": "GLD", "side": "SHORT", "remaining_quantity": 1, "limit_price": 190},
        {"symbol": "GLD", "side": "BUY", "remaining_quantity": 1, "limit_price": 0},
        "not_an_order",
    ],
)
def test_invalid_existing_open_order_blocks_new_paper_intents(pending):
    from copy import deepcopy

    doc = _doc()
    doc["open_orders"] = [pending]
    original = deepcopy(doc)
    out = orders_apply(doc)
    assert str(doc) == str(original)  # stable even for NaN fixtures
    assert out["order_plan"]["orders"] == []
    assert out["order_plan"]["reason_code"] == "malformed_existing_open_order"
    assert out["broker_execution_allowed"] is False


def test_installed_orders_cli_rejects_coercive_finite_policy(tmp_path):
    doc = _doc()
    doc["policy"]["execution"]["max_spread_bps"] = True
    process = subprocess.run(
        [sys.executable, "scripts/rfa-orders"],
        cwd=ROOT,
        input=json.dumps(doc),
        text=True,
        capture_output=True,
        check=True,
    )
    payload = json.loads(process.stdout)
    assert payload["order_plan"]["status"] == "not_ready"
    assert payload["order_plan"]["reason_code"] == "missing_or_invalid_execution_policy"
    assert not payload["order_plan"]["orders"]
    assert payload["broker_execution_allowed"] is False


def test_policy_valid_defaults_and_pending_cash_reservation_still_work():
    doc = _doc()
    baseline = orders_apply(doc)
    assert baseline["order_plan"]["status"] == "candidate_paper_only"
    pending = _doc()
    pending["open_orders"] = [
        {"symbol": "GLD", "side": "BUY", "remaining_quantity": 2, "limit_price": 190.0},
    ]
    result = orders_apply(pending)
    assert result["order_plan"]["remaining_free_cash"] == 620.0
    assert any(
        x["reason_code"] == "open_order_requires_reconciliation"
        for x in result["order_plan"]["blocked"]
    )
    assert result["order_plan"]["broker_execution_allowed"] is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_spread_bps", 1000),
        ("max_book_age_hours", 72),
        ("max_quote_age_seconds", 86400),
    ],
)
def test_paper_local_execution_sanity_ceiling_is_inclusive(field, value):
    doc = _doc()
    doc["policy"]["execution"][field] = value
    result = orders_apply(doc)
    assert result["order_plan"]["status"] == "candidate_paper_only"
    assert result["order_plan"]["broker_execution_allowed"] is False


@pytest.mark.parametrize(
    "changes",
    [
        {"quantity": float("nan")},
        {"quantity": float("inf")},
        {"quantity": 0},
        {"quantity": -2},
        {"quantity": True},
        {"quantity": "4"},
        {"bid": "99.9"},
        {"bid": float("inf")},
        {"ask": float("nan")},
        {"tick_size": True},
        {"tick_size": "0.01"},
        {"tick_size": float("nan")},
        {"tick_size": 0},
        {"lot_size": False},
        {"lot_size": "1"},
        {"lot_size": float("inf")},
        {"lot_size": -1},
        {"quantity": 1e308, "lot_size": 1e-308},
    ],
)
def test_strict_ladder_parameters_no_bool_or_fractional_windows(changes):
    args = {
        "symbol": "GLD",
        "side": "BUY",
        "quantity": 12,
        "bid": 99.9,
        "ask": 100.1,
        "tick_size": 0.01,
        "lot_size": 1,
    }
    args.update(changes)
    with pytest.raises(ValueError, match="invalid ladder configuration"):
        propose_levels(**args)


@pytest.mark.parametrize(
    "windows",
    [
        (True, 39, 78),
        [12.5, 39, 78],
        ("12", 39, 78),
        [0, 39, 78],
        [12, 39, 501],
        [12, 39],
        [12, 39, 78, 79],
        {"short": 12, "medium": 39, "long": 78},
        None,
    ],
)
def test_model_horizon_clock_contract_does_not_truncate(windows):
    with pytest.raises(ValueError, match="invalid forward bar horizons"):
        propose_levels(
            symbol="GLD",
            side="BUY",
            quantity=12,
            bid=99.9,
            ask=100.1,
            bars_per_window=windows,
        )


@pytest.mark.parametrize(
    "bad",
    [
        True,
        False,
        "1",
        "0.01",
        {"size": 1},
        None,
        float("nan"),
        float("inf"),
        float("-inf"),
        -1,
        0,
        1e400,
    ],
)
@pytest.mark.parametrize("key", ["lot_size", "tick_size"])
def test_malformed_quote_increment_is_blocked_not_a_crashing_cli(key, bad):
    doc = _doc()
    doc["quotes"]["GLD"][key] = bad
    result = orders_apply(doc)
    assert not any(order["symbol"] == "GLD" for order in result["order_plan"]["orders"])
    assert {"symbol": "GLD", "reason_code": "invalid_lot_or_tick_size"} in (
        result["order_plan"]["blocked"]
    )
    checked = execution_gate_apply(result)["execution_gate"]
    assert checked["paper_plan_valid"] is False
    assert checked["broker_execution_allowed"] is False


@pytest.mark.parametrize(
    "windows",
    [
        [True, 39, 78],
        [12.5, 39, 78],
        ["12", 39, 78],
        [12, 39],
        [12, 39, 501],
        None,
    ],
)
def test_order_policy_invalid_horizon_fails_before_ladder(windows):
    doc = _doc()
    doc["policy"]["execution"]["bars_per_window"] = windows
    result = orders_apply(doc)
    assert result["order_plan"]["orders"] == []
    assert result["order_plan"]["status"] == "not_ready"
    assert result["order_plan"]["reason_code"] == "missing_or_invalid_execution_policy"
    assert execution_gate_apply(result)["execution_gate"]["paper_plan_valid"] is False


def test_positive_fractional_lot_and_tick_retain_model_behavior():
    doc = _doc()
    doc["quotes"]["GLD"]["lot_size"] = 0.5
    doc["quotes"]["GLD"]["tick_size"] = 0.05
    direct = orders_apply(doc)
    assert any(o["symbol"] == "GLD" for o in direct["order_plan"]["orders"])
    assert all(
        o["quantity"] > 0
        and abs(o["quantity"] / 0.5 - round(o["quantity"] / 0.5)) < 1e-7
        for o in direct["order_plan"]["orders"]
        if o["symbol"] == "GLD"
    )
    assert (
        execution_gate_apply(direct)["execution_gate"]["broker_execution_allowed"]
        is False
    )


def test_installed_paper_quote_sidecar_rejects_bool_tick_with_reason(tmp_path):
    doc = _doc()
    sidecar = tmp_path / "quotes.json"
    doc["quotes"]["GLD"]["tick_size"] = True
    sidecar.write_text(json.dumps(doc.pop("quotes")))
    result = subprocess.run(
        [sys.executable, "scripts/rfa-orders", "--quotes", str(sidecar)],
        input=json.dumps(doc),
        text=True,
        capture_output=True,
        cwd=ROOT,
        check=True,
    )
    candidate = json.loads(result.stdout)
    assert not any(o["symbol"] == "GLD" for o in candidate["order_plan"]["orders"])
    assert {"symbol": "GLD", "reason_code": "invalid_lot_or_tick_size"} in (
        candidate["order_plan"]["blocked"]
    )
    assert candidate["broker_execution_allowed"] is False


@pytest.mark.parametrize(
    "bad",
    [
        [0.01] * 60 + [float("nan")],
        [0.01] * 60 + [float("inf")],
        [0.01] * 60 + [float("-inf")],
        [0.01] * 60 + [-1.01],
        [0.01] * 60 + [10.01],
        [True] * 60,
        ["0.001"] * 60,
        [[0.001]] * 60,
        {"a": 0.001},
        0.001,
        np.asarray(0.001),
        np.ones((2, 60)) * 0.001,
        [0.001] * 100_001,
    ],
)
def test_corrupt_touch_history_is_not_silently_reweighted_to_empirical(bad):
    with pytest.raises(InvalidTouchHistoryError, match="historical return"):
        propose_levels(
            symbol="GLD",
            side="BUY",
            quantity=12,
            bid=99.9,
            ask=100.1,
            historical_returns=bad,
        )


def test_complete_unchanged_touch_history_is_deterministic_and_not_fill_claim():
    series = [0.001, -0.002, 0.003, 0.0] * 20
    kwargs = {
        "symbol": "GLD",
        "side": "BUY",
        "quantity": 12,
        "bid": 99.9,
        "ask": 100.1,
        "historical_returns": series,
        "bars_per_window": [12, 39, 78],
    }
    first, method = propose_levels(**kwargs)
    again, second_method = propose_levels(**kwargs)
    assert first == again
    assert method == second_method == "empirical_touch_scenarios_uncalibrated"
    assert len(series) == 80
    assert first and all(x["estimated_fill_probability"] is None for x in first)
    no_data, fallback = propose_levels(
        symbol="GLD",
        side="BUY",
        quantity=12,
        bid=99.9,
        ask=100.1,
        historical_returns=None,
    )
    assert no_data and fallback == "heuristic_offsets_uncalibrated"
    too_few, fallback = propose_levels(
        symbol="GLD",
        side="BUY",
        quantity=12,
        bid=99.9,
        ask=100.1,
        historical_returns=[0.01] * 59,
    )
    assert too_few and fallback == "heuristic_offsets_uncalibrated"


def test_malformed_return_sample_blocks_relevant_paper_asset_and_last_hop():
    doc = _doc()
    doc["quotes"]["GLD"]["historical_returns"] = [0.001] * 60 + [float("nan")]
    result = orders_apply(doc)
    assert not any(o["symbol"] == "GLD" for o in result["order_plan"]["orders"])
    assert {"symbol": "GLD", "reason_code": "invalid_historical_return_evidence"} in (
        result["order_plan"]["blocked"]
    )
    checked = execution_gate_apply(result)["execution_gate"]
    assert checked["paper_plan_valid"] is False
    assert checked["broker_execution_allowed"] is False


def test_installed_quote_sidecar_rejects_stringified_return_samples(tmp_path):
    doc = _doc()
    sidecar = tmp_path / "quotes.json"
    doc["quotes"]["GLD"]["historical_returns"] = ["0.001"] * 60
    sidecar.write_text(json.dumps(doc.pop("quotes")))
    run = subprocess.run(
        [sys.executable, "scripts/rfa-orders", "--quotes", str(sidecar)],
        cwd=ROOT,
        input=json.dumps(doc),
        text=True,
        capture_output=True,
        check=True,
    )
    result = json.loads(run.stdout)
    assert {"symbol": "GLD", "reason_code": "invalid_historical_return_evidence"} in (
        result["order_plan"]["blocked"]
    )
    assert not any(o["symbol"] == "GLD" for o in result["order_plan"]["orders"])
    assert result["broker_execution_allowed"] is False
    assert result["order_plan"]["order_submission_authorized"] is False


@pytest.mark.parametrize("side", ["BUY", "SELL"])
def test_overflowed_empirical_path_rejected_not_clipped(side):
    # Each observation is individually finite and within the explicitly
    # documented sample domain. 11**500 is not representable as float64.
    with pytest.raises(
        InvalidTouchHistoryError, match="historical return simulation overflow"
    ):
        propose_levels(
            symbol="GLD",
            side=side,
            quantity=12,
            bid=99.9,
            ask=100.1,
            historical_returns=[10.0] * 60,
            bars_per_window=[500, 500, 500],
        )


def test_overflowed_touch_history_blocks_asset_and_final_paper_screen():
    from copy import deepcopy

    doc = _doc()
    doc["policy"]["execution"]["bars_per_window"] = [500, 500, 500]
    doc["quotes"]["GLD"]["historical_returns"] = [10.0] * 60
    before = deepcopy(doc)
    planned = orders_apply(doc)
    assert doc == before
    assert {"symbol": "GLD", "reason_code": "invalid_historical_return_evidence"} in (
        planned["order_plan"]["blocked"]
    )
    assert not any(o["symbol"] == "GLD" for o in planned["order_plan"]["orders"])
    checked = execution_gate_apply(planned)["execution_gate"]
    assert checked["paper_plan_valid"] is False
    assert checked["broker_execution_allowed"] is False
    assert checked["new_risk_authorized"] is False
    assert checked["order_submission_authorized"] is False


def test_installed_quotes_cli_blocks_overflowed_touch_scenarios(tmp_path):
    doc = _doc()
    doc["policy"]["execution"]["bars_per_window"] = [500, 500, 500]
    doc["quotes"]["GLD"]["historical_returns"] = [10.0] * 60
    quote_file = tmp_path / "quotes.json"
    quote_file.write_text(json.dumps(doc.pop("quotes")), encoding="utf-8")
    response = subprocess.run(
        [sys.executable, "scripts/rfa-orders", "--quotes", str(quote_file)],
        cwd=ROOT,
        input=json.dumps(doc),
        text=True,
        capture_output=True,
        check=True,
    )
    planned = json.loads(response.stdout)
    assert {"symbol": "GLD", "reason_code": "invalid_historical_return_evidence"} in (
        planned["order_plan"]["blocked"]
    )
    assert not any(o["symbol"] == "GLD" for o in planned["order_plan"]["orders"])
    assert planned["order_plan"]["order_submission_authorized"] is False
    assert planned["broker_execution_allowed"] is False
