"""#466: first eligible quote crossing a LIMIT is not a fill or authorization."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from reflexive.research.paper_event_ledger import PaperOrder, order_plan_sha256
from reflexive.research.paper_next_quote_preflight import FirstKnownQuote
from reflexive.research.paper_order_quote_bindings import (
    ModeledAcceptanceReceipt,
    plan_order_bound_quote_candidates,
)

_ORIGIN = datetime(2026, 11, 19, 12, tzinfo=UTC)
_SHA = "a" * 64


def clock(s: int) -> str:
    return (_ORIGIN + timedelta(seconds=s)).isoformat()


def order(side: str = "BUY", limit: float = 100.0) -> PaperOrder:
    return PaperOrder(
        order_id="lim:466",
        symbol="SPY:ARCA",
        side=side,
        quantity=2.0,
        limit_price=limit,
    )


def quote(
    *,
    receipt: str = "q:1",
    observed: int = 30,
    known: int = 32,
    bid: float = 99.9,
    ask: float = 100.1,
    **kwargs,
) -> FirstKnownQuote:
    values = {
        "security_id": "SPY:ARCA",
        "venue_id": "ARCA",
        "session_id": "2026-11-19-regular",
        "calendar_sha256": _SHA,
        "receipt_id": receipt,
        "revision_id": "r1",
        "observed_at": clock(observed),
        "source_published_at": clock(observed + 1),
        "first_available_at": clock(known),
        "bid": bid,
        "ask": ask,
        "market_open": True,
        "halted": False,
        "source_sha256": "b" * 64,
    }
    return FirstKnownQuote(**(values | kwargs))


def evaluate(
    *,
    side: str = "BUY",
    limit: float = 100.0,
    quotes: list[FirstKnownQuote] | None = None,
    cutoff: int = 120,
) -> dict:
    ticket = order(side, limit)
    receipt = ModeledAcceptanceReceipt(
        order_id=ticket.order_id,
        security_id=ticket.symbol,
        venue_id="ARCA",
        session_id="2026-11-19-regular",
        calendar_sha256=_SHA,
        side=side,
        quantity=ticket.quantity,
        limit_price=limit,
        order_plan_sha256=order_plan_sha256([ticket]),
        acceptance_receipt_id="ack:1",
        acceptance_source_sha256="c" * 64,
        submitted_at=clock(0),
        accepted_at=clock(10),
        acceptance_first_available_at=clock(20),
    )
    return plan_order_bound_quote_candidates(
        order=ticket,
        acceptance=receipt,
        quotes=[quote()] if quotes is None else quotes,
        decision_asof=clock(-10),
        replay_asof=clock(cutoff),
        max_quote_age_seconds=120,
    )


def screen(report: dict) -> dict:
    return report["first_quote_limit_screen"]


@pytest.mark.parametrize(
    "side,limit,bid,ask,expected_price",
    [
        ("BUY", 101.0, 99.9, 100.1, 100.1),
        ("BUY", 100.1, 99.9, 100.1, 100.1),
        ("SELL", 99.0, 99.9, 100.1, 99.9),
        ("SELL", 99.9, 99.9, 100.1, 99.9),
    ],
)
def test_exact_and_crossed_limit_are_only_quoted_marketability(
    side, limit, bid, ask, expected_price
):
    result = evaluate(side=side, limit=limit, quotes=[quote(bid=bid, ask=ask)])
    status = screen(result)
    assert result["verdict"] == "RESEARCH_SOURCE_CANDIDATE_NO_FILL"
    assert status["status"] == "QUOTE_CROSSES_LIMIT_RESEARCH_ONLY_NO_FILL"
    assert status["opposing_quote_price"] == expected_price
    assert status["quote_receipt_id"] == "q:1"
    assert status["quote_revision_id"] == "r1"
    assert status["quote_first_available_at"] == clock(32)
    assert result["broker_execution_allowed"] is False
    assert result["paper_orders_executed"] is False
    assert result["actual_fill_attested"] is False
    assert result["tradable_execution_timing_verified"] is False


@pytest.mark.parametrize(
    "side,limit,bid,ask,expected_price",
    [
        ("BUY", 100.0, 99.9, 100.1, 100.1),
        ("BUY", 100.09999999, 99.9, 100.1, 100.1),
        ("SELL", 100.0, 99.9, 100.1, 99.9),
        ("SELL", 99.90000001, 99.9, 100.1, 99.9),
    ],
)
def test_nonmarketable_limit_never_claims_quote_cross_or_fill(
    side, limit, bid, ask, expected_price
):
    result = evaluate(side=side, limit=limit, quotes=[quote(bid=bid, ask=ask)])
    status = screen(result)
    assert status["status"] == "LIMIT_NOT_MARKETABLE_NO_FILL"
    assert status["opposing_quote_price"] == expected_price
    assert result["verdict"] == "RESEARCH_SOURCE_CANDIDATE_NO_FILL"
    assert result["broker_execution_allowed"] is False


def test_earliest_source_quote_is_not_replaced_by_later_favorable_price():
    earlier = quote(receipt="q:early", observed=30, known=32, ask=101.0)
    later = quote(receipt="q:late", observed=45, known=47, bid=98.9, ask=99.0)
    expected = evaluate(limit=100, quotes=[earlier, later])
    assert screen(expected)["status"] == "LIMIT_NOT_MARKETABLE_NO_FILL"
    assert screen(expected)["quote_receipt_id"] == "q:early"
    assert evaluate(limit=100, quotes=[later, earlier]) == expected


def test_earliest_available_source_quote_can_be_marketable_without_fill():
    earlier = quote(receipt="q:early", observed=30, known=32, bid=98.9, ask=99.0)
    later = quote(receipt="q:late", observed=45, known=47, ask=102.0)
    result = evaluate(quotes=[later, earlier])
    assert screen(result)["status"] == "QUOTE_CROSSES_LIMIT_RESEARCH_ONLY_NO_FILL"
    assert screen(result)["quote_receipt_id"] == "q:early"
    assert result["actual_fill_attested"] is False


def test_no_quote_or_halted_quote_does_not_get_marketability_assessment():
    for quotes in ([], [quote(halted=True)], [quote(market_open=False)]):
        result = evaluate(quotes=quotes)
        assert result["verdict"] == "INCONCLUSIVE_NO_ELIGIBLE_QUOTE"
        assert screen(result)["status"] == "NO_UNAMBIGUOUS_ELIGIBLE_QUOTE_NO_FILL"
        assert screen(result)["opposing_quote_price"] is None
        assert result["new_risk_authorized"] is False


def test_first_known_tie_fails_closed_and_has_no_marketable_quote():
    first = quote(receipt="q:1")
    second = replace(first, receipt_id="q:2", bid=98.0, ask=98.1)
    result = evaluate(quotes=[second, first])
    assert result["verdict"] == "AMBIGUOUS_NO_FILL"
    assert screen(result)["status"] == "NO_UNAMBIGUOUS_ELIGIBLE_QUOTE_NO_FILL"
    assert screen(result)["opposing_quote_price"] is None


def test_future_known_correction_cannot_change_historical_marketability_digest():
    first = quote()
    corrected = replace(
        first,
        revision_id="r2",
        first_available_at=clock(150),
        source_sha256="d" * 64,
        bid=98.0,
        ask=98.1,
    )
    baseline = evaluate(quotes=[first], cutoff=120)
    assert evaluate(quotes=[corrected, first], cutoff=120) == baseline


def test_limit_alone_changes_marketability_and_content_digest():
    q = quote()
    a = evaluate(limit=100.0, quotes=[q])
    b = evaluate(limit=101.0, quotes=[q])
    assert screen(a)["status"] == "LIMIT_NOT_MARKETABLE_NO_FILL"
    assert screen(b)["status"] == "QUOTE_CROSSES_LIMIT_RESEARCH_ONLY_NO_FILL"
    assert a["report_sha256"] != b["report_sha256"]


def test_sell_uses_bid_not_ask():
    q = quote(bid=98.0, ask=102.0)
    r = evaluate(side="SELL", limit=100.0, quotes=[q])
    assert screen(r)["status"] == "LIMIT_NOT_MARKETABLE_NO_FILL"
    assert screen(r)["opposing_quote_price"] == 98.0


def test_research_report_is_nonmutating_and_has_no_execution_permission():
    original = quote(bid=99.9, ask=100.1)
    before = repr(original)
    r = evaluate(quotes=[original])
    assert repr(original) == before
    for key in (
        "promotion_authorized",
        "broker_execution_allowed",
        "new_risk_authorized",
        "paper_orders_executed",
        "actual_fill_attested",
        "tradable_execution_timing_verified",
    ):
        assert r[key] is False


def test_versioned_limit_screen_is_digest_bound_not_a_passive_fill_claim():
    rejected = evaluate(limit=100.0)
    crossed = evaluate(limit=101.0)
    assert rejected["schema"] == "rfa/order-bound-first-known-quote-preflight/2"
    assert crossed["schema"] == rejected["schema"]
    assert screen(rejected)["schema"] == "rfa/first-known-opposing-quote-limit-screen/1"
    assert screen(rejected)["source_quote_crosses_limit"] is False
    assert screen(crossed)["source_quote_crosses_limit"] is True
    assert screen(rejected)["fills_or_trading_authorized"] is False
    assert screen(crossed)["fills_or_trading_authorized"] is False
    assert (
        rejected["quote_source_report_sha256"] == crossed["quote_source_report_sha256"]
    )
    assert rejected["report_sha256"] != crossed["report_sha256"]
