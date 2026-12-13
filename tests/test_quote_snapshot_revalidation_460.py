"""#460: never trust a previously frozen source object at replay time."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from reflexive.research.paper_next_quote_preflight import (
    FirstKnownQuote,
    plan_first_known_quote_candidates,
)

BASE = datetime(2026, 11, 19, 12, tzinfo=UTC)


def at(sec):
    return (BASE + timedelta(seconds=sec)).isoformat()


def quote(**changes):
    d = {
        "security_id": "SPY:ARCA",
        "venue_id": "ARCA",
        "session_id": "2026-11-19-regular",
        "calendar_sha256": "a" * 64,
        "receipt_id": "q1",
        "revision_id": "r1",
        "observed_at": at(20),
        "source_published_at": at(21),
        "first_available_at": at(22),
        "bid": 99.0,
        "ask": 100.0,
        "market_open": True,
        "halted": False,
        "source_sha256": "b" * 64,
    }
    return FirstKnownQuote(**(d | changes))


def plan(quotes):
    return plan_first_known_quote_candidates(
        quotes,
        security_id="SPY:ARCA",
        venue_id="ARCA",
        session_id="2026-11-19-regular",
        calendar_sha256="a" * 64,
        decision_asof=at(-100),
        submitted_at=at(0),
        accepted_at=at(10),
        replay_asof=at(60),
        max_quote_age_seconds=120,
    )


def test_original_stable_source_is_research_candidate():
    original = quote()
    assert plan([original])["verdict"] == "RESEARCH_SOURCE_CANDIDATE_NO_FILL"
    assert original == quote()


@pytest.mark.parametrize(
    "field,new_value",
    [
        ("first_available_at", at(0)),
        ("source_published_at", at(50)),
        ("source_published_at", at(19)),
        ("market_open", "true"),
        ("market_open", 1),
        ("halted", 0),
        ("halted", "false"),
        ("bid", float("nan")),
        ("bid", True),
        ("ask", 98.0),
        ("source_sha256", "forged"),
        ("revision_id", "not valid revision"),
    ],
)
def test_post_constructor_invariant_tampering_must_fail_before_replay(field, new_value):
    observation = quote()
    # Explicitly demonstrate frozen dataclass is not a capability boundary.
    with pytest.raises((AttributeError, TypeError)):
        setattr(observation, field, new_value)
    object.__setattr__(observation, field, new_value)
    with pytest.raises(ValueError):
        plan([observation])


def test_valid_source_mutation_after_constructor_creates_distinct_snapshot_digest():
    observation = quote()
    baseline = plan([observation])
    object.__setattr__(observation, "bid", 98.0)
    changed = plan([observation])
    assert changed["verdict"] == baseline["verdict"]
    assert changed["report_sha256"] != baseline["report_sha256"]
    assert changed["known_quote_vintages"][0]["bid"] == 98.0


def test_future_known_revision_does_not_rewrite_earlier_report():
    original = quote()
    later = replace(
        original,
        revision_id="r2",
        first_available_at=at(100),
        source_sha256="d" * 64,
        bid=95.0,
    )
    assert plan([original, later]) == plan([original])


def test_mutation_of_original_after_report_does_not_mutate_returned_snapshot():
    original = quote()
    before = plan([original])
    object.__setattr__(original, "market_open", False)
    assert before["known_quote_vintages"][0]["market_open"] is True
    after = plan([original])
    assert after["verdict"] == "INCONCLUSIVE_NO_ELIGIBLE_QUOTE"


def test_source_order_permutation_digest_remains_stable():
    first = quote()
    second = replace(
        quote(),
        receipt_id="q2",
        observed_at=at(30),
        source_published_at=at(31),
        first_available_at=at(32),
    )
    assert plan([first, second]) == plan([second, first])


def test_eligibility_never_grants_actual_broker_or_capital_authority():
    result = plan([quote()])
    assert result["broker_execution_allowed"] is False
    assert result["actual_fill_attested"] is False
    assert result["paper_orders_executed"] is False
    assert result["new_risk_authorized"] is False


def test_bounded_replay_rejects_oversized_list_before_snapshot_copy():
    repeated = quote()
    with pytest.raises(ValueError, match="bounded typed list"):
        plan([repeated] * 253)
