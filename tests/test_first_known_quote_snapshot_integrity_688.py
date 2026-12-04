"""Adversarial original-source input integrity for model-only first-known quotes."""
from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

import reflexive.research.paper_next_quote_preflight as preflight

BASE = datetime(2026, 11, 19, 12, tzinfo=UTC)


def time(seconds: int) -> str:
    return (BASE + timedelta(seconds=seconds)).isoformat()


def quote(**changes: object) -> preflight.FirstKnownQuote:
    values = {
        "security_id": "SPY", "venue_id": "ARCA", "session_id": "NYSE-20261119",
        "calendar_sha256": "a" * 64, "receipt_id": "receipt-1", "revision_id": "v1",
        "observed_at": time(20), "source_published_at": time(21), "first_available_at": time(22),
        "bid": 100.0, "ask": 100.1, "market_open": True, "halted": False,
        "source_sha256": "b" * 64,
    }
    values.update(changes)
    return preflight.FirstKnownQuote(**values)


def plan(receipts: list[preflight.FirstKnownQuote]) -> dict:
    return preflight.plan_first_known_quote_candidates(
        receipts, security_id="SPY", venue_id="ARCA",
        session_id="NYSE-20261119", calendar_sha256="a" * 64,
        decision_asof=time(-10), submitted_at=time(0), accepted_at=time(10),
        replay_asof=time(100), max_quote_age_seconds=120,
    )


@pytest.mark.parametrize(("field", "value"), [
    ("bid", 0.0),
    ("ask", -1.0),
    ("bid", 101.0),
    ("bid", True),
    ("ask", float("inf")),
    ("market_open", 1),
    ("halted", "false"),
    ("source_sha256", "unverified"),
    ("calendar_sha256", "wrong"),
    ("observed_at", time(23)),
    ("revision_id", "!! invalid !!"),
])
def test_post_construct_invalid_source_cannot_become_research_candidate(field: str, value: object) -> None:
    source = quote()
    object.__setattr__(source, field, value)
    with pytest.raises(ValueError):
        plan([source])


def test_post_validation_source_mutation_cannot_switch_halt_to_tradable(monkeypatch: pytest.MonkeyPatch) -> None:
    source = quote(halted=True)
    original_utc = preflight._utc
    fired = False

    def mutate_during_real_clock_evaluation(value: object):
        nonlocal fired
        if value == source.observed_at and not fired:
            fired = True
            object.__setattr__(source, "halted", False)
        return original_utc(value)

    monkeypatch.setattr(preflight, "_utc", mutate_during_real_clock_evaluation)
    report = plan([source])
    assert fired
    assert report["verdict"] == "INCONCLUSIVE_NO_ELIGIBLE_QUOTE"
    assert report["known_quote_vintages"][0]["halted"] is True
    assert report["broker_execution_allowed"] is False


def test_valid_future_known_bad_revision_is_still_invisible_asof() -> None:
    current = quote()
    future = replace(quote(receipt_id="later"), observed_at=time(101),
                     source_published_at=time(102), first_available_at=time(103))
    object.__setattr__(future, "market_open", "spoofed")
    # A future-unavailable corruption must not change an earlier as-of result.
    assert plan([current, future]) == plan([current])


def test_stable_source_input_is_not_mutated() -> None:
    current = quote()
    before = replace(current)
    assert plan([current])["first_candidate"]["receipt_id"] == current.receipt_id
    assert current == before
