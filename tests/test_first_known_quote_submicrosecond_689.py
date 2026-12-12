"""Reject silently truncated sub-microsecond replay and quote source clocks."""
from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from reflexive.research.paper_next_quote_preflight import (
    FirstKnownQuote,
    plan_first_known_quote_candidates,
)

T0 = datetime(2026, 11, 19, 12, tzinfo=UTC)


def stamp(seconds: int) -> str:
    return (T0 + timedelta(seconds=seconds)).isoformat()


def quote(**changes: object) -> FirstKnownQuote:
    args = {
        "security_id": "SPY", "venue_id": "ARCA", "session_id": "NYSE-20261119",
        "calendar_sha256": "a" * 64, "receipt_id": "q1", "revision_id": "v1",
        "observed_at": stamp(20), "source_published_at": stamp(21),
        "first_available_at": stamp(22), "bid": 100.0, "ask": 100.1,
        "market_open": True, "halted": False, "source_sha256": "b" * 64,
    }
    args.update(changes)
    return FirstKnownQuote(**args)


def run(quotes: list[FirstKnownQuote], **changes: object) -> dict:
    args = {
        "security_id": "SPY", "venue_id": "ARCA", "session_id": "NYSE-20261119",
        "calendar_sha256": "a" * 64, "decision_asof": stamp(0),
        "submitted_at": stamp(5), "accepted_at": stamp(10),
        "replay_asof": stamp(22), "max_quote_age_seconds": 120,
    }
    args.update(changes)
    return plan_first_known_quote_candidates(quotes, **args)


@pytest.mark.parametrize(("field", "value"), [
    ("first_available_at", "2026-11-19T12:00:22.000000001+00:00"),
    ("first_available_at", "2026-11-19T07:00:22.000000001-05:00"),
    ("first_available_at", "2026-11-19T12:00:22,000000001+00:00"),
    ("source_published_at", "2026-11-19T12:00:21.000000001Z"),
    ("observed_at", "2026-11-19T12:00:20.000000001Z"),
])
def test_constructor_refuses_silent_nanosecond_truncation(field: str, value: str) -> None:
    with pytest.raises(ValueError, match="precision"):
        quote(**{field: value})


def test_source_age_over_max_by_one_nanosecond_is_not_rounded_eligible() -> None:
    with pytest.raises(ValueError, match="precision"):
        quote(observed_at=stamp(20), source_published_at=stamp(21),
              first_available_at="2026-11-19T12:01:20.000000001Z")


def test_replay_cutoff_submicrosecond_cannot_enable_earlier_report() -> None:
    with pytest.raises(ValueError, match="precision"):
        run([quote()], replay_asof="2026-11-19T12:00:22.000000001+00:00")


def test_submission_after_acceptance_by_one_nanosecond_is_not_hidden() -> None:
    with pytest.raises(ValueError, match="precision"):
        run([quote()], submitted_at="2026-11-19T12:00:10.000000002Z",
            accepted_at="2026-11-19T12:00:10.000000001Z")


def test_microsecond_precision_is_still_supported_without_execution_claim() -> None:
    q = quote(source_published_at="2026-11-19T12:00:21.000001Z")
    result = run([q])
    assert result["verdict"] == "RESEARCH_SOURCE_CANDIDATE_NO_FILL"
    assert result["broker_execution_allowed"] is False


def test_future_available_with_microsecond_precision_remains_invisible() -> None:
    q = quote()
    future = replace(q, receipt_id="q2",
                     source_published_at="2026-11-19T12:00:22.000001Z",
                     first_available_at="2026-11-19T12:00:22.000002Z")
    assert run([q, future]) == run([q])


def test_fractional_offset_cannot_hide_future_quote_availability() -> None:
    with pytest.raises(ValueError, match="offset precision"):
        quote(first_available_at="2026-11-19T12:00:22-00:00:00.000001")
