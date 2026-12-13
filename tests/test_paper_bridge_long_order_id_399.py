"""A valid long order ID must not overflow synthetic transition event IDs.

The bridge emits modeled-only acknowledgments, never broker receipts.
"""
from __future__ import annotations

import re
from copy import deepcopy

import pytest

from reflexive.research.paper_event_ledger import (
    PaperLedgerPolicy,
    PaperOrder,
    order_plan_sha256,
)
from reflexive.research.paper_fill_event_bridge import replay_single_modeled_bar_fill
from reflexive.research.paper_fills import FillAssumptions


def replay(order_id: str, *, quantity: float = 10.0, side: str = "BUY"):
    order = PaperOrder(order_id=order_id, symbol="GLD", side=side,
                       quantity=quantity, limit_price=101.0 if side == "BUY" else 99.0)
    policy = PaperLedgerPolicy(
        decision_asof="2026-11-06T13:59:00Z",
        replay_asof="2026-11-06T14:04:00Z",
        order_plan_sha256=order_plan_sha256([order]),
        minimum_cash_usd=0.0, max_modeled_fee_bps=100.0,
        max_quote_age_seconds=300,
    )
    bar = {
        "symbol": "GLD", "start_at": "2026-11-06T14:01:00Z",
        "end_at": "2026-11-06T14:02:00Z",
        "quote_asof": "2026-11-06T14:00:59Z",
        "bid": 99.9, "ask": 100.1, "volume": 10000.0,
        "volatility": 0.0, "halted": False,
    }
    prior = deepcopy(bar)
    out = replay_single_modeled_bar_fill(
        order=order, bar=bar, submitted_at="2026-11-06T14:00:00Z",
        evaluated_at="2026-11-06T14:03:00Z",
        assumptions=FillAssumptions(), policy=policy,
        initial_cash_usd=50_000.0,
        initial_shares={"GLD": quantity} if side == "SELL" else {},
    )
    assert bar == prior
    assert out["status"] == "research_only_modeled_single_bar"
    assert out["broker_execution_allowed"] is False
    assert out["paper_replay"]["broker_execution_allowed"] is False
    expected_status = "FILLED" if quantity == 10.0 else "PARTIALLY_FILLED"
    assert out["paper_replay"]["orders"][order_id]["status"] == expected_status
    return out


@pytest.mark.parametrize("length", [110, 111, 120, 127, 128])
def test_all_ledger_legal_long_order_ids_replay_without_transition_overflow(length):
    order_id = "A" * length
    result = replay(order_id)
    ids = [t["event_id"] for t in result["modeled_transitions"]]
    assert len(ids) == len(set(ids)) == 3
    assert all(1 <= len(eid) <= 128 for eid in ids)
    assert all(re.fullmatch(r"[A-Za-z0-9_.:-]+", eid) for eid in ids)
    assert [t["sequence"] for t in result["modeled_transitions"]] == [1, 2, 3]
    assert all(t["order_id"] == order_id for t in result["modeled_transitions"])
    assert result["paper_replay"]["cash_total_usd"] < 50_000.0


def test_short_order_ids_keep_original_receipt_identifiers():
    result = replay("short-159")
    assert [t["event_id"] for t in result["modeled_transitions"]] == [
        "short-159:synthetic-submit", "short-159:synthetic-ack",
        "short-159:synthetic-bar-fill",
    ]


def test_long_identifiers_are_deterministic_and_collision_resistant_across_full_id():
    one_id = "P" * 127 + "A"
    two_id = "P" * 127 + "B"
    first = replay(one_id)
    repeat = replay(one_id)
    other = replay(two_id)
    assert first == repeat
    ids_first = {e["event_id"] for e in first["modeled_transitions"]}
    ids_other = {e["event_id"] for e in other["modeled_transitions"]}
    assert ids_first.isdisjoint(ids_other)
    assert first["paper_replay"]["source_sha256"] != other["paper_replay"]["source_sha256"]


def test_partial_fill_long_id_retains_funding_and_ledger_reservation():
    order_id = "Z" * 128
    result = replay(order_id, quantity=300.0)
    assert result["model_receipt"]["status"] == "paper_simulated_partial"
    assert result["paper_replay"]["orders"][order_id]["status"] == "PARTIALLY_FILLED"
    assert result["paper_replay"]["orders"][order_id]["remaining"] == 100.0
    assert result["paper_replay"]["cash_reserved_usd"] > 0
    assert result["original_broker_ack_or_fill_attested"] is False


def test_exact_legacy_id_capacity_boundary():
    order_id = "A" * 109
    result = replay(order_id)
    assert result["modeled_transitions"][2]["event_id"] == (
        order_id + ":synthetic-bar-fill")
    assert len(result["modeled_transitions"][2]["event_id"]) == 128


def test_long_valid_sell_keeps_owned_share_cash_and_settlement_conservation():
    oid = "S" * 128
    result = replay(oid, side="SELL")
    assert result["model_receipt"]["status"] == "paper_simulated_full"
    assert result["paper_replay"]["owned_shares"]["GLD"] == 0.0
    assert result["paper_replay"]["cash_total_usd"] > 50_000.0
    assert result["paper_replay"]["modeled_total_fees_usd"] >= 0
    assert result["paper_replay"]["broker_execution_allowed"] is False
