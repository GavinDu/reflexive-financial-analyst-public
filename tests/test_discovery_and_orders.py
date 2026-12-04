"""Point-in-time, event-lifecycle, and fail-closed paper execution tests."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from reflexive.research.discovery import AnomalyStore, detect_anomalies
from reflexive.research.discovery.news import detect_news_events
from reflexive.platform.jobs.anomaly_scan import scan
from reflexive.research.execution import propose_levels
from rfa.orders import apply as orders_apply
from rfa.execution_gate import apply as execution_gate_apply
from rfa.brief import apply as brief_apply

ROOT = Path(__file__).resolve().parents[1]


def _close():
    rng = np.random.default_rng(4)
    ts = pd.date_range("2026-10-01", periods=82, freq="h", tz="UTC")
    sp = 100 * np.cumprod(1 + rng.normal(0, .0008, len(ts)))
    gold = 200 * np.cumprod(1 + rng.normal(0, .0008, len(ts)))
    gold[-1] *= .85
    return pd.DataFrame({"SPY": sp, "GLD": gold}, index=ts)


def _doc():
    return {
        "schema": "rfa/1", "asof": "2026-11-06T15:00:00+00:00",
        "book": {"asof": "2026-11-06T14:55:00+00:00", "total_market_value": 10000,
                 "positions": [{"ticker": "SPY", "quantity": 60, "market_value": 6000},
                               {"ticker": "GLD", "quantity": 10, "market_value": 2000},
                               {"ticker": "CASH", "market_value": 2000}]},
        "policy": {"constraints": {"cash_floor": .10},
                   "execution": {"max_quote_age_seconds": 900, "min_trade_notional": 25,
                                 "commission_bps": 2}},
        "proposal": {"status": "candidate", "assets": ["SPY", "GLD", "CASH"],
                     "weights": [.5, .3, .2]},
        "gate": {"act": True},
        "quotes": {"SPY": {"bid": 99.95, "ask": 100.05, "asof": "2026-11-06T14:59:00Z"},
                   "GLD": {"bid": 199.95, "ask": 200.05, "asof": "2026-11-06T14:59:00Z"}},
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
        {"published_at": "2026-11-06T10:00:00Z", "available_at": "2026-11-06T10:00:00Z",
         "headline": "Regulator delays new data center construction permits",
         "entities": ["GLD"], "source": "Wire", "dedup_key": "one", "severity": .8},
        {"published_at": "2026-11-06T10:01:00Z", "fetched_at": "2026-11-06T10:02:00Z",
         "headline": "Regulator delays new data center construction permits",
         "entities": ["GLD"], "source": "Copy", "dedup_key": "two", "severity": .8},
        {"published_at": "2026-11-06T16:01:00Z", "available_at": "2026-11-06T16:01:00Z",
         "headline": "Other future story", "source": "Wire", "dedup_key": "future"},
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
    assert next(e for e in b["events"] if e["event_id"] == eid)["status"] == "investigating"
    store = AnomalyStore(db)
    assert store.conn.execute("SELECT COUNT(*) FROM anomaly_events").fetchone()[0] == len(a["events"])
    assert store.conn.execute("SELECT COUNT(*) FROM anomaly_audit").fetchone()[0] == len(a["events"]) + 1
    store.close()


def test_limit_ladder_conserves_quantities_and_marks_probabilities():
    levels, method = propose_levels(symbol="GLD", side="BUY", quantity=12,
                                    bid=99.9, ask=100.1, historical_returns=[-.002, .003] * 40)
    assert method == "empirical_touch_scenarios_uncalibrated"
    assert sum(x["quantity"] for x in levels) == 12
    assert all(x["estimated_fill_probability"] is None for x in levels)
    assert all(a["limit_price"] > b["limit_price"] for a,b in zip(levels, levels[1:]))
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
    assert {x["reason_code"] for x in result["order_plan"]["blocked"]} == {
        "unknown_sellable_quantity", "stale_or_future_quote"}


def test_cash_reservation_and_partial_fill_guard():
    doc = _doc()
    doc["book"]["positions"][2]["market_value"] = 0
    result = orders_apply(doc)
    assert not any(o["side"] == "BUY" for o in result["order_plan"]["orders"])
    assert any(x["reason_code"] == "insufficient_uncommitted_cash" for x in result["order_plan"]["blocked"])
    out = execution_gate_apply(orders_apply(_doc()))
    out["order_plan"]["orders"].append({**out["order_plan"]["orders"][0]})
    assert "duplicate_order_id" in execution_gate_apply(out)["execution_gate"]["reason_codes"]


def test_cli_stages_do_not_mutate_other_keys(tmp_path):
    quote_path = tmp_path / "quotes.json"
    quote_path.write_text(json.dumps(_doc()["quotes"]))
    doc = _doc()
    del doc["quotes"]
    first = subprocess.run([sys.executable, "scripts/rfa-orders", "--quotes", str(quote_path)],
                           cwd=ROOT, input=json.dumps(doc), text=True, capture_output=True, check=True)
    second = subprocess.run([sys.executable, "scripts/rfa-execution-gate"],
                            cwd=ROOT, input=first.stdout, text=True, capture_output=True, check=True)
    result = json.loads(second.stdout)
    assert result["execution_gate"]["paper_plan_valid"]
    assert result["proposal"] == doc["proposal"]


def test_open_orders_prevent_double_submission_and_reserve_cash():
    doc = _doc()
    doc["open_orders"] = [{"symbol": "GLD", "side": "BUY", "remaining_quantity": 2,
                           "limit_price": 190.0, "commission_bps": 0}]
    out = orders_apply(doc)
    assert any(x["reason_code"] == "open_order_requires_reconciliation" for x in out["order_plan"]["blocked"])
    assert not any(o["symbol"] == "GLD" for o in out["order_plan"]["orders"])
    assert out["order_plan"]["remaining_free_cash"] == 620.0


def test_online_scan_script_offline_replay(tmp_path):
    csv = tmp_path / "prices.csv"
    db = tmp_path / "scan.sqlite3"
    _close().to_csv(csv)
    run = subprocess.run([sys.executable, "scripts/rfa-anomaly-scan", "--prices", str(csv),
                          "--db", str(db), "--threshold", "4"], cwd=ROOT,
                         capture_output=True, text=True, check=True)
    result = json.loads(run.stdout)
    assert result["count"] >= 1
    assert db.exists()


def test_news_context_cannot_fall_back_to_publication_as_if_ingested():
    frame = _close()
    current = frame.index[-1]
    news = [
        {"published_at": (current - pd.Timedelta(days=1)).isoformat(),
         "headline": "Old publication, missing source receipt",
         "dedup_key": "publication-alone", "entities": ["GLD"]},
        {"published_at": (current - pd.Timedelta(days=1)).isoformat(),
         "recorded_at": (current + pd.Timedelta(hours=1)).isoformat(),
         "headline": "Late import after the observed bar",
         "dedup_key": "late-import", "entities": ["GLD"]},
        {"published_at": (current - pd.Timedelta(days=1)).isoformat(),
         "fetched_at": (current - pd.Timedelta(hours=3)).isoformat(),
         "recorded_at": (current - pd.Timedelta(hours=1)).isoformat(),
         "headline": "Contemporaneous article receipt",
         "dedup_key": "available-now", "entities": ["GLD"]},
    ]
    events = detect_anomalies(frame, asof=current.isoformat(),
                              threshold=4, news=news)
    gold = [e for e in events if e["asset"] == "GLD"]
    assert gold
    assert all("publication-alone" not in e["news_refs"] for e in gold)
    assert all("late-import" not in e["news_refs"] for e in gold)
    assert any("available-now" in e["news_refs"] for e in gold)
    discovery = detect_news_events(
        news, asof=current.isoformat(), max_age_hours=36)
    assert len(discovery) == 1
    assert discovery[0]["first_observed_at"] == (
        current - pd.Timedelta(hours=1)).isoformat()



def _paper_gate_doc(**overrides):
    doc = {
        "schema": "rfa/1",
        "gate": {"act": True},
        "policy": {"constraints": {"cash_floor": 0.1}},
        "book": {"total_market_value": 10000.0, "positions": [
            {"ticker": "SPY", "quantity": 50.0, "market_value": 5000.0},
            {"ticker": "CASH", "market_value": 5000.0},
        ]},
        "order_plan": {
            "mode": "paper_only", "status": "candidate_paper_only",
            "orders": [{"order_id": "paper-b1", "symbol": "SPY",
                        "side": "BUY", "quantity": 20.0, "limit_price": 100.0}],
        },
    }
    doc.update(overrides)
    return doc


def test_independent_paper_gate_subtracts_existing_buy_cash_commitments():
    doc = _paper_gate_doc(open_orders=[
        {"symbol": "GLD", "side": "BUY", "remaining_quantity": 25.0,
         "limit_price": 100.0},
    ])
    checked = execution_gate_apply(doc)["execution_gate"]
    assert checked["pending_buy_notional"] == pytest.approx(2500.0)
    assert checked["available_uncommitted_cash"] == pytest.approx(1500.0)
    assert checked["paper_plan_valid"] is False
    assert "cash_reservation_exceeded" in checked["reason_codes"]
    assert checked["broker_execution_allowed"] is False


def test_independent_paper_gate_rejects_overlapping_existing_sell_lots():
    doc = _paper_gate_doc()
    doc["order_plan"]["orders"] = [
        {"order_id": "paper-s1", "symbol": "SPY", "side": "SELL",
         "quantity": 30.0, "limit_price": 99.0},
    ]
    doc["open_orders"] = [
        {"symbol": "SPY", "side": "SELL", "remaining_quantity": 25.0,
         "limit_price": 99.0},
    ]
    checked = execution_gate_apply(doc)["execution_gate"]
    assert checked["paper_plan_valid"] is False
    assert "sellable_quantity_exceeded" in checked["reason_codes"]
    assert "unreconciled_existing_open_order" in checked["reason_codes"]


@pytest.mark.parametrize("change", [
    {"book": {"total_market_value": float("inf"), "positions": [
        {"ticker": "CASH", "market_value": 5000.0}]}},
    {"book": {"total_market_value": 10000.0, "positions": [
        {"ticker": "CASH", "market_value": float("inf")}]}},
    {"book": {"total_market_value": 10000.0, "positions": [
        {"ticker": "CASH", "market_value": float("nan")}]}},
    {"policy": {"constraints": {"cash_floor": float("nan")}}},
])
def test_independent_paper_gate_nonfinite_book_cannot_approve_order(change):
    checked = execution_gate_apply(_paper_gate_doc(**change))["execution_gate"]
    assert checked["paper_plan_valid"] is False
    assert "invalid_paper_book_or_cash_policy" in checked["reason_codes"]


def test_independent_paper_gate_rejects_malformed_existing_open_order():
    doc = _paper_gate_doc(open_orders=[
        {"symbol": "SPY", "side": "BUY", "remaining_quantity": "10",
         "limit_price": 100.0},
    ])
    out = execution_gate_apply(doc)["execution_gate"]
    assert not out["paper_plan_valid"]
    assert "malformed_open_order_ledger" in out["reason_codes"]
