"""#458 order identity, source-known acceptance and quote preflight invariants."""

from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from reflexive.research.paper_event_ledger import PaperOrder, order_plan_sha256
from reflexive.research.paper_next_quote_preflight import FirstKnownQuote
from reflexive.research.paper_order_quote_bindings import (
    ModeledAcceptanceReceipt,
    plan_order_bound_quote_candidates,
)

T0 = datetime(2026, 11, 19, 12, tzinfo=UTC)
SHA = "a" * 64
SOURCE = "b" * 64


def at(second):
    return (T0 + timedelta(seconds=second)).isoformat()


def paper_ticket(**kwargs):
    fields = {
        "order_id": "order:01",
        "symbol": "SPY:ARCA",
        "side": "BUY",
        "quantity": 10.0,
        "limit_price": 101.0,
    }
    return PaperOrder(**(fields | kwargs))


def order(**kwargs):
    fields = {
        "order_id": "order:01",
        "security_id": "SPY:ARCA",
        "venue_id": "ARCA",
        "session_id": "2026-11-19-regular",
        "calendar_sha256": SHA,
        "side": "BUY",
        "quantity": 10.0,
        "limit_price": 101.0,
        "order_plan_sha256": order_plan_sha256([paper_ticket()]),
        "acceptance_receipt_id": "ack:1",
        "acceptance_source_sha256": "d" * 64,
        "submitted_at": at(0),
        "accepted_at": at(10),
        "acceptance_first_available_at": at(30),
    }
    return ModeledAcceptanceReceipt(**(fields | kwargs))


def quote(i=1, **kwargs):
    fields = {
        "security_id": "SPY:ARCA",
        "venue_id": "ARCA",
        "session_id": "2026-11-19-regular",
        "calendar_sha256": SHA,
        "receipt_id": f"quote:{i}",
        "revision_id": "r1",
        "observed_at": at(40 + i),
        "source_published_at": at(41 + i),
        "first_available_at": at(42 + i),
        "bid": 99.0,
        "ask": 99.1,
        "market_open": True,
        "halted": False,
        "source_sha256": SOURCE,
    }
    return FirstKnownQuote(**(fields | kwargs))


def run(acceptance=None, quotes=None, ticket=None, **policy):
    return plan_order_bound_quote_candidates(
        order=paper_ticket() if ticket is None else ticket,
        acceptance=order() if acceptance is None else acceptance,
        quotes=[quote()] if quotes is None else quotes,
        decision_asof=policy.get("decision_asof", at(-50)),
        replay_asof=policy.get("replay_asof", at(120)),
        max_quote_age_seconds=policy.get("max_quote_age_seconds", 120),
    )


def test_binds_order_and_first_known_acceptance_receipt():
    r = run()
    assert r["verdict"] == "RESEARCH_SOURCE_CANDIDATE_NO_FILL"
    assert r["order_id"] == "order:01"
    assert r["order_plan_sha256"] == order_plan_sha256([paper_ticket()])
    assert r["acceptance_source_sha256"] == "d" * 64
    assert r["quote_source_report"]["first_candidate"]["receipt_id"] == "quote:1"
    for name in (
        "original_order_accepted_attested",
        "original_quote_source_attested",
        "broker_execution_allowed",
        "new_risk_authorized",
        "paper_orders_executed",
        "actual_fill_attested",
        "promotion_authorized",
    ):
        assert r[name] is False


@pytest.mark.parametrize(
    "changes",
    [
        {"order_id": "order:02"},
        {"side": "SELL"},
        {"quantity": 20.0},
        {"limit_price": 102.0},
        {"order_plan_sha256": "e" * 64},
    ],
)
def test_cannot_forge_order_or_plan_sha_without_matching_canonical_paper_order(changes):
    with pytest.raises(ValueError, match="canonical pinned PaperOrder"):
        run(acceptance=order(**changes))


@pytest.mark.parametrize(
    "changes",
    [
        {"acceptance_receipt_id": "ack:2"},
        {"acceptance_source_sha256": "e" * 64},
        {"acceptance_first_available_at": at(31)},
    ],
)
def test_changed_acceptance_source_changes_report_digest(changes):
    original = quote()
    r1 = run(quotes=[original])
    r2 = run(acceptance=order(**changes), quotes=[original])
    assert r1["report_sha256"] != r2["report_sha256"]
    assert original == quote()


def test_consistent_canonical_paper_order_changes_bind_distinct_report():
    changed = paper_ticket(side="SELL", quantity=5.0, limit_price=99.0)
    receipt = order(
        side="SELL",
        quantity=5.0,
        limit_price=99.0,
        order_plan_sha256=order_plan_sha256([changed]),
    )
    assert (
        run(ticket=changed, acceptance=receipt)["report_sha256"]
        != run()["report_sha256"]
    )


def test_independent_original_canonical_order_schema_rejects_typeless_or_wrong_order():
    with pytest.raises(TypeError, match="canonical typed PaperOrder"):
        run(ticket={"order_id": "order:01", "symbol": "SPY:ARCA"})
    with pytest.raises(ValueError, match="canonical pinned PaperOrder"):
        run(ticket=paper_ticket(side="SELL"))


def test_quote_observed_after_venue_ack_but_before_ack_known_cannot_be_candidate():
    early = quote(
        observed_at=at(20), source_published_at=at(21), first_available_at=at(22)
    )
    r = run(quotes=[early])
    assert r["verdict"] == "INCONCLUSIVE_NO_ELIGIBLE_QUOTE"
    assert (
        r["quote_source_report"]["known_quote_vintages"][0]["status"]
        == "not_post_acceptance"
    )


def test_quote_same_instant_order_receipt_known_cannot_be_candidate():
    instant = quote(
        observed_at=at(30), source_published_at=at(31), first_available_at=at(32)
    )
    assert run(quotes=[instant])["verdict"] == "INCONCLUSIVE_NO_ELIGIBLE_QUOTE"


def test_both_clocks_used_and_later_quote_remains_eligible():
    old = quote(
        i=1, observed_at=at(29), source_published_at=at(29), first_available_at=at(31)
    )
    fresh = quote(i=2)
    r = run(quotes=[old, fresh])
    assert r["quote_source_report"]["first_candidate"]["receipt_id"] == "quote:2"
    assert (
        r["quote_source_report"]["known_quote_vintages"][0]["status"]
        == "not_post_acceptance"
    )


def test_order_receipt_known_only_after_replay_cutoff_fails_closed():
    with pytest.raises(ValueError, match="first-known acceptance beyond replay"):
        run(acceptance=order(acceptance_first_available_at=at(150)))


def test_future_known_quote_revision_cannot_change_earlier_asof():
    old = quote()
    corrected = replace(
        old,
        revision_id="r2",
        bid=98,
        ask=98.1,
        source_sha256="e" * 64,
        first_available_at=at(140),
    )
    assert run(quotes=[old], replay_asof=at(100)) == run(
        quotes=[corrected, old], replay_asof=at(100)
    )


def test_timezone_offset_equivalence_same_digest():
    first = order()
    second = replace(
        first,
        submitted_at="2026-11-19T07:00:00-05:00",
        accepted_at="2026-11-19T07:00:10-05:00",
        acceptance_first_available_at="2026-11-19T07:00:30-05:00",
    )
    assert run(acceptance=first) == run(acceptance=second)


def test_quote_source_match_is_literal_and_typed():
    for update in (
        {"security_id": "QQQ:ARCA"},
        {"venue_id": "NASDAQ"},
        {"session_id": "2026-11-20-regular"},
        {"calendar_sha256": "f" * 64},
    ):
        with pytest.raises(ValueError, match="mismatch"):
            run(quotes=[quote(**update)])


@pytest.mark.parametrize(
    "changes",
    [
        {"side": "buy"},
        {"side": 1},
        {"quantity": True},
        {"quantity": "10"},
        {"quantity": float("nan")},
        {"quantity": float("inf")},
        {"quantity": -1.0},
        {"quantity": 10**10000},
        {"limit_price": 0},
        {"limit_price": "100"},
        {"order_id": ""},
        {"order_plan_sha256": "forged"},
        {"acceptance_source_sha256": "0"},
        {"submitted_at": "not-a-clock"},
        {"submitted_at": "2026-11-19T12:00:00"},
        {"accepted_at": at(-1)},
        {"acceptance_first_available_at": at(9)},
    ],
)
def test_malformed_or_noncausal_acceptance_receipts_fail_closed(changes):
    with pytest.raises((TypeError, ValueError)):
        order(**changes)


def test_invalid_claimed_decision_clock():
    with pytest.raises(ValueError):
        run(decision_asof=at(50))


def test_immutable_input_and_reordered_quote_rows_same_digest():
    arr = [quote(2), quote(1)]
    original = deepcopy(arr)
    assert run(quotes=arr) == run(quotes=arr[::-1])
    assert arr == original


def test_same_instant_quote_tie_cannot_choose_favorable_bid():
    a = quote(1)
    b = replace(
        quote(2),
        observed_at=a.observed_at,
        source_published_at=a.source_published_at,
        first_available_at=a.first_available_at,
        bid=90.0,
        ask=90.1,
    )
    r = run(quotes=[b, a])
    assert r["verdict"] == "AMBIGUOUS_NO_FILL"
    assert r["quote_source_report"]["first_candidate"] is None


def test_no_quotes_and_halting_cannot_create_fill():
    assert run(quotes=[])["verdict"] == "INCONCLUSIVE_NO_ELIGIBLE_QUOTE"
    assert (
        run(quotes=[quote(halted=True)])["verdict"] == "INCONCLUSIVE_NO_ELIGIBLE_QUOTE"
    )


def test_receipt_cannot_be_paper_order_or_trading_authorization():
    r = run()
    assert "broker_order_id" not in r
    assert "broker_execution_allowed" in r and r["broker_execution_allowed"] is False
    assert (
        "tradable_execution_timing_verified" in r
        and r["tradable_execution_timing_verified"] is False
    )
