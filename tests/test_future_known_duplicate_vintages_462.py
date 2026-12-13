"""#462 historical as-of view must be invariant to later-known duplicate receipts."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from reflexive.research.paper_event_ledger import PaperOrder, order_plan_sha256
from reflexive.research.paper_next_quote_preflight import (
    FirstKnownQuote,
    plan_first_known_quote_candidates,
)
from reflexive.research.paper_order_quote_bindings import (
    ModeledAcceptanceReceipt,
    plan_order_bound_quote_candidates,
)

T0 = datetime(2026, 11, 19, 12, tzinfo=UTC)


def at(seconds):
    return (T0 + timedelta(seconds=seconds)).isoformat()


def source():
    return FirstKnownQuote(
        security_id="SPY:ARCA",
        venue_id="ARCA",
        session_id="2026-11-19-regular",
        calendar_sha256="a" * 64,
        receipt_id="source:01",
        revision_id="v1",
        observed_at=at(40),
        source_published_at=at(41),
        first_available_at=at(42),
        bid=100.0,
        ask=100.1,
        market_open=True,
        halted=False,
        source_sha256="b" * 64,
    )


def report(quotes, *, cutoff=120):
    return plan_first_known_quote_candidates(
        quotes,
        security_id="SPY:ARCA",
        venue_id="ARCA",
        session_id="2026-11-19-regular",
        calendar_sha256="a" * 64,
        decision_asof=at(-10),
        submitted_at=at(0),
        accepted_at=at(10),
        replay_asof=at(cutoff),
        max_quote_age_seconds=120,
    )


def bound(quotes, *, cutoff=120):
    order = PaperOrder(
        order_id="a:1", symbol="SPY:ARCA", side="BUY", quantity=1.0, limit_price=101.0
    )
    receipt = ModeledAcceptanceReceipt(
        order_id="a:1",
        security_id="SPY:ARCA",
        venue_id="ARCA",
        session_id="2026-11-19-regular",
        calendar_sha256="a" * 64,
        side="BUY",
        quantity=1.0,
        limit_price=101.0,
        order_plan_sha256=order_plan_sha256([order]),
        acceptance_receipt_id="ack:1",
        acceptance_source_sha256="c" * 64,
        submitted_at=at(0),
        accepted_at=at(10),
        acceptance_first_available_at=at(20),
    )
    return plan_order_bound_quote_candidates(
        order=order,
        acceptance=receipt,
        quotes=quotes,
        decision_asof=at(-10),
        replay_asof=at(cutoff),
        max_quote_age_seconds=120,
    )


def future_duplicate():
    first = source()
    correction = replace(
        first, bid=99.0, ask=99.1, source_sha256="d" * 64, first_available_at=at(180)
    )
    return first, correction


def test_future_known_same_receipt_revision_cannot_poison_old_asof_report():
    first, correction = future_duplicate()
    baseline = report([first])
    assert baseline["verdict"] == "RESEARCH_SOURCE_CANDIDATE_NO_FILL"
    assert report([correction, first]) == baseline
    assert report([first, correction]) == baseline


def test_future_known_duplicate_does_not_poison_order_bound_report():
    first, correction = future_duplicate()
    assert bound([correction, first]) == bound([first])
    assert bound([first, correction]) == bound([first])


def test_duplicate_becomes_invalid_once_both_receipts_known_at_cutoff():
    first, correction = future_duplicate()
    with pytest.raises(ValueError, match="duplicate quote receipt revision"):
        report([first, correction], cutoff=200)
    with pytest.raises(ValueError, match="duplicate quote receipt revision"):
        bound([first, correction], cutoff=200)


def test_asof_view_never_silently_ignores_duplicate_known_before_cutoff():
    first = source()
    duplicate = replace(first, first_available_at=at(45))
    with pytest.raises(ValueError, match="duplicate quote receipt revision"):
        report([first, duplicate])


def test_future_known_different_revision_stays_invisible_to_older_asof():
    first, correction = future_duplicate()
    correction = replace(correction, revision_id="v2")
    assert report([first, correction]) == report([first])


# Not ported from #462: two tests that required future-known rows to be
# validated at ingress. main's paper_next_quote_preflight deliberately keeps
# every future-known revision invisible to an older as-of view, including a
# malformed or other-security correction, so that newer rule is kept.


def test_earliest_cutoff_with_no_known_source_is_explicitly_inconclusive():
    first, correction = future_duplicate()
    r = report([first, correction], cutoff=35)
    assert r["verdict"] == "INCONCLUSIVE_NO_ELIGIBLE_QUOTE"
    assert r["known_quote_vintages"] == []
    assert r["broker_execution_allowed"] is False
    assert r["actual_fill_attested"] is False
