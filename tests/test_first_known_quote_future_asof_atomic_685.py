"""#685: future-known source corrections must not change an earlier as-of candidate."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import pytest

from reflexive.research.paper_next_quote_preflight import (
    FirstKnownQuote,
    plan_first_known_quote_candidates,
)


def quote(**changes):
    values = {
        "security_id": "SPY", "venue_id": "ARCX", "session_id": "NYSE-20261125",
        "calendar_sha256": "c" * 64, "receipt_id": "quote-1", "revision_id": "v1",
        "observed_at": "2026-11-25T15:00:02+00:00",
        "source_published_at": "2026-11-25T15:00:02.200000+00:00",
        "first_available_at": "2026-11-25T15:00:03+00:00",
        "bid": 100.0, "ask": 100.02, "market_open": True, "halted": False,
        "source_sha256": "a" * 64,
    }
    values.update(changes)
    return FirstKnownQuote(**values)


def plan(quotes):
    return plan_first_known_quote_candidates(
        quotes, security_id="SPY", venue_id="ARCX", session_id="NYSE-20261125",
        calendar_sha256="c" * 64,
        decision_asof="2026-11-25T14:59:59+00:00",
        submitted_at="2026-11-25T15:00:00+00:00",
        accepted_at="2026-11-25T15:00:01+00:00",
        replay_asof="2026-11-25T15:01:00+00:00",
        max_quote_age_seconds=120,
    )


def future(**changes):
    return quote(
        receipt_id="later", revision_id="v2",
        observed_at="2026-11-25T15:01:02+00:00",
        source_published_at="2026-11-25T15:01:02.200000+00:00",
        first_available_at="2026-11-25T15:01:03+00:00",
        **changes,
    )


def test_baseline_research_candidate_has_no_trading_authority():
    result = plan([quote()])
    assert result["verdict"] == "RESEARCH_SOURCE_CANDIDATE_NO_FILL"
    assert result["broker_execution_allowed"] is False
    assert result["paper_orders_executed"] is False
    assert result["quote_first_known_original_source_attested"] is False


@pytest.mark.parametrize("field,bad", [
    ("venue_id", "XNAS"),
    ("security_id", "QQQ"),
    ("session_id", "NYSE-20261126"),
    ("calendar_sha256", "d" * 64),
])
def test_future_known_cross_source_vintage_cannot_rewrite_previous_asof_hash(field, bad):
    old = quote()
    late = future(**{field: bad})
    original = plan([old])
    revised = plan([old, late])
    assert revised == original


def test_future_known_duplicate_receipt_revision_does_not_change_old_decision():
    old = quote()
    later = future()
    later = replace(later, receipt_id=old.receipt_id, revision_id=old.revision_id)
    assert plan([old, later]) == plan([old])


def test_future_only_cross_venue_quote_is_invisible_before_its_source_receipt():
    result = plan([future(venue_id="XNAS")])
    assert result["verdict"] == "INCONCLUSIVE_NO_ELIGIBLE_QUOTE"
    assert result["known_quote_vintages"] == []


def test_future_after_known_remains_invariant_to_order_and_price():
    old = quote()
    later = future(ask=1.0, bid=1.0)
    assert plan([old, later]) == plan([later, old]) == plan([old])


def test_asof_input_list_and_receipts_not_mutated():
    data = [quote(), future()]
    prior = deepcopy(data)
    plan(data)
    assert data == prior


def test_duplicate_receipts_already_known_remain_forbidden():
    a = quote()
    b = replace(a, source_sha256="b" * 64)
    with pytest.raises(ValueError, match="duplicate"):
        plan([a, b])


def test_known_cross_venue_source_remains_forbidden():
    with pytest.raises(ValueError, match="mismatch"):
        plan([quote(venue_id="XNAS")])
