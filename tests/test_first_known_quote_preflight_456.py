"""#456 model-only post-acceptance quote source preflight contract."""
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from reflexive.research.paper_next_quote_preflight import (
    FirstKnownQuote,
    plan_first_known_quote_candidates,
)

SHA = "a" * 64
SOURCE = "b" * 64
T0 = datetime(2026, 11, 19, 12, tzinfo=UTC)


def stamp(seconds: int) -> str:
    return (T0 + timedelta(seconds=seconds)).isoformat()


def quote(idx=1, **fields):
    fields0 = {
        "security_id": "SPY:ARCA", "venue_id": "ARCA", "session_id": "2026-11-19-regular",
        "calendar_sha256": SHA, "receipt_id": f"q{idx}", "revision_id": "r1",
        "observed_at": stamp(20 * idx), "source_published_at": stamp(20 * idx + 1),
        "first_available_at": stamp(20 * idx + 2),
        "bid": 100.0, "ask": 100.1, "market_open": True, "halted": False,
        "source_sha256": SOURCE,
    }
    return FirstKnownQuote(**(fields0 | fields))


def run(receipts=None, **kwargs):
    fields = {"security_id": "SPY:ARCA", "venue_id": "ARCA",
                  "session_id": "2026-11-19-regular", "calendar_sha256": SHA,
                  "decision_asof": stamp(-100), "submitted_at": stamp(0),
                  "accepted_at": stamp(10), "replay_asof": stamp(120),
                  "max_quote_age_seconds": 120}
    return plan_first_known_quote_candidates(
        [quote(1)] if receipts is None else receipts, **(fields | kwargs))


def test_honest_first_known_post_acceptance_is_research_not_execution():
    report = run()
    assert report["verdict"] == "RESEARCH_SOURCE_CANDIDATE_NO_FILL"
    assert report["first_candidate"]["receipt_id"] == "q1"
    for field in ("broker_execution_allowed", "paper_orders_executed",
                  "new_risk_authorized", "promotion_authorized",
                  "quote_executable_at_venue_verified", "actual_fill_attested",
                  "tradable_execution_timing_verified", "venue_calendar_original_source_attested"):
        assert report[field] is False


def test_future_known_quote_or_revision_cannot_rewrite_earlier_asof_sha():
    first = quote(1)
    corrected = replace(first, revision_id="r2", bid=101, ask=101.2,
                        source_sha256="c"*64, first_available_at=stamp(200))
    report1 = run([first], replay_asof=stamp(100))
    report2 = run([corrected, first], replay_asof=stamp(100))
    assert report1 == report2
    assert run([corrected, first], replay_asof=stamp(250))["report_sha256"] != report1["report_sha256"]


def test_source_input_permutation_does_not_choose_favorable_price():
    a, b = quote(1), quote(2)
    assert run([a, b]) == run([b, a])
    assert run([b, a])["first_candidate"]["receipt_id"] == a.receipt_id


def test_simultaneous_first_known_quotes_are_ambiguous_no_fill():
    a = quote(1)
    # Source first-known may not precede observed/published; update clocks atomically.
    b = replace(quote(2), observed_at=a.observed_at,
                source_published_at=a.source_published_at,
                first_available_at=a.first_available_at)
    result = run([b, a])
    assert result["verdict"] == "AMBIGUOUS_NO_FILL"
    assert result["first_candidate"] is None


@pytest.mark.parametrize("change", [
    {"observed_at": stamp(10), "source_published_at": stamp(11), "first_available_at": stamp(12)},
    {"observed_at": stamp(9), "source_published_at": stamp(11), "first_available_at": stamp(12)},
    {"market_open": False}, {"halted": True},
])
def test_same_instant_or_prior_acceptance_and_closed_halted_not_eligible(change):
    row = quote(1, **change)
    out = run([row])
    assert out["verdict"] == "INCONCLUSIVE_NO_ELIGIBLE_QUOTE"
    assert out["first_candidate"] is None


def test_stale_quote_first_known_at_action_does_not_fill_even_if_recent_market_timestamp():
    q = quote(1, first_available_at=stamp(200))
    result = run([q], replay_asof=stamp(250), max_quote_age_seconds=60)
    assert result["verdict"] == "INCONCLUSIVE_NO_ELIGIBLE_QUOTE"
    assert result["known_quote_vintages"][0]["status"] == "stale_first_known_quote"


def test_stale_first_quote_does_not_censor_newer_eligible_receipt():
    old = quote(1, first_available_at=stamp(200))
    new = quote(2, observed_at=stamp(201), source_published_at=stamp(202), first_available_at=stamp(203))
    assert run([old, new], replay_asof=stamp(250), max_quote_age_seconds=60)["first_candidate"]["receipt_id"] == "q2"


def test_no_data_is_inconclusive_not_future_or_no_fill_imputation():
    out = run([])
    assert out["verdict"] == "INCONCLUSIVE_NO_ELIGIBLE_QUOTE"
    assert out["known_quote_vintages"] == []
    assert out["first_candidate"] is None


def test_policy_changes_affect_same_quote_digest():
    assert run(max_quote_age_seconds=60)["report_sha256"] != run(max_quote_age_seconds=120)["report_sha256"]


@pytest.mark.parametrize("mutation", [
    {"security_id": "QQQ:ARCA"}, {"venue_id": "NASDAQ"},
    {"session_id": "2026-11-20-regular"},
    {"calendar_sha256": "c"*64},
])
def test_security_venue_and_calendar_cannot_be_substituted(mutation):
    with pytest.raises(ValueError, match="mismatch"):
        run([quote(1, **mutation)])


def test_duplicate_source_revision_refused_even_if_prices_differ():
    a = quote(1)
    with pytest.raises(ValueError, match="duplicate quote receipt"):
        run([a, replace(a, bid=99.0)])


@pytest.mark.parametrize("mutation", [
    {"market_open": 1}, {"halted": "false"}, {"bid": True},
    {"bid": float("nan")}, {"ask": float("inf")},
    {"bid": 101.0}, {"source_sha256": "unsigned"},
    {"observed_at": "2026-11-19T12:00:20"},
    {"source_published_at": stamp(19)},
    {"first_available_at": stamp(19)},
])
def test_untrusted_ill_typed_or_noncausal_receipt_refused(mutation):
    with pytest.raises(ValueError):
        quote(1, **mutation)


@pytest.mark.parametrize("policy", [-1, 0, 1.0, True, 86401])
def test_invalid_policy_denied(policy):
    with pytest.raises(ValueError, match="quote-age policy"):
        run(max_quote_age_seconds=policy)


def test_invalid_clock_or_future_acceptance_denied():
    with pytest.raises(ValueError):
        run(accepted_at=stamp(300))
    with pytest.raises(ValueError):
        run(submitted_at="2026-11-19T12:00:00")


def test_late_revisions_do_not_supply_post_acceptance_market_time():
    revised = quote(1, observed_at=stamp(10), source_published_at=stamp(90),
                    first_available_at=stamp(95))
    assert run([revised])["verdict"] == "INCONCLUSIVE_NO_ELIGIBLE_QUOTE"


def test_no_current_completed_bar_volume_or_volatility_in_contract():
    assert "volume" not in FirstKnownQuote.__dataclass_fields__
    assert "volatility" not in FirstKnownQuote.__dataclass_fields__


def test_offset_equivalence_and_microsecond_bound_reproducible():
    a = quote(1)
    b = replace(a, observed_at="2026-11-19T07:00:20-05:00",
                source_published_at="2026-11-19T07:00:21-05:00",
                first_available_at="2026-11-19T07:00:22-05:00")
    assert run([a]) == run([b])
    exact = quote(1, first_available_at=stamp(80))
    assert run([exact], max_quote_age_seconds=60)["first_candidate"] is not None
    beyond = replace(exact, first_available_at="2026-11-19T12:01:20.000001Z")
    assert run([beyond], max_quote_age_seconds=60)["verdict"] == "INCONCLUSIVE_NO_ELIGIBLE_QUOTE"
