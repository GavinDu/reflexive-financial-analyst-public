"""#484: source-bar research replay must revalidate caller-owned receipt snapshots.

The source objects are only caller-asserted; passing does not attest a venue
or broker, and no modeled source window can become an executable fill.
"""
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from reflexive.research.paper_bar_source_windows import (
    ModeledBarReceipt,
    plan_causal_bar_windows,
)

T0 = datetime(2026, 11, 19, 12, tzinfo=UTC)


def at(seconds: int) -> str:
    return (T0 + timedelta(seconds=seconds)).isoformat()


def source(**changes) -> ModeledBarReceipt:
    fields = {
        "symbol": "SPY", "source_id": "bar:1", "start_at": at(0), "end_at": at(30),
        "first_available_at": at(31), "quote_at": at(-20),
        "quote_first_available_at": at(-10), "halted": False,
        "bid": 100.0, "ask": 100.02, "volume": 10000.0, "volatility": 0.01,
    }
    return ModeledBarReceipt(**(fields | changes))


def plan(bars: list[ModeledBarReceipt]) -> dict:
    return plan_causal_bar_windows(
        bars, symbol="SPY", decision_asof=at(-200),
        submitted_at=at(-60), replay_asof=at(500),
        max_quote_age_seconds=120,
    )


def test_original_valid_bar_eligible_but_not_executable():
    b = source()
    report = plan([b])
    assert report["candidate_bar_ids"] == ["bar:1"]
    assert report["source_vendor_attested"] is False
    assert report["broker_execution_allowed"] is False
    assert report["modeled_fill_executed"] is False
    assert report["order_submission_authorized"] is False


@pytest.mark.parametrize("field, replacement", [
    ("first_available_at", at(20)),  # claimed known before observed bar ends
    ("end_at", at(0)),                # zero-duration source bar
    ("start_at", at(40)),             # ends before source interval starts
    ("halted", 0),                    # untyped false bypasses halt guard
    ("halted", "false"),              # untyped nonempty string alters status
    ("bid", 110.0),                   # crossed bid/ask after constructor
    ("ask", 99.0),                    # crossed ask below bid
    ("volume", -1.0),                 # negative liquidity used by paper model
    ("volatility", -0.5),             # negative impact input
    ("source_id", "invalid receipt"),
    ("source_id", ""),
    ("source_id", 12),
    ("bid", "100.0"),
    ("volume", True),
    ("volatility", True),
])
def test_corrupt_post_constructor_bar_cannot_be_replayed(field, replacement):
    bar = source()
    with pytest.raises((AttributeError, TypeError)):
        setattr(bar, field, replacement)
    # An untrusted in-process producer can bypass frozen= via low-level writes.
    object.__setattr__(bar, field, replacement)
    with pytest.raises(ValueError):
        plan([bar])


def test_valid_post_constructor_source_change_is_new_report_not_old_cached_data():
    b = source()
    original = plan([b])
    object.__setattr__(b, "bid", 99.0)
    updated = plan([b])
    assert original["report_sha256"] != updated["report_sha256"]
    assert updated["bar_windows"][0]["bid"] == 99.0
    assert original["bar_windows"][0]["bid"] == 100.0


def test_report_not_mutated_by_later_caller_changes():
    b = source()
    old = plan([b])
    object.__setattr__(b, "halted", True)
    new = plan([b])
    assert old["candidate_bar_ids"] == ["bar:1"]
    assert new["candidate_bar_ids"] == []
    assert new["bar_windows"][0]["status"] == "halted_no_fill"


def test_source_input_list_is_not_mutated_and_policy_digest_stays_stable():
    b = source()
    original = [b]
    a = plan(original)
    c = plan(original)
    assert a == c
    assert original == [b]


def test_already_invalid_new_receipt_remains_rejected_on_construction():
    with pytest.raises(ValueError, match="out of order"):
        source(first_available_at=at(20))
    with pytest.raises(ValueError, match="literal bool"):
        source(halted=0)


def test_duplicate_valid_source_id_still_denied():
    b = source()
    nextbar = replace(b, start_at=at(60), end_at=at(90),
                      first_available_at=at(91), quote_at=at(40),
                      quote_first_available_at=at(50))
    with pytest.raises(ValueError, match="duplicate source"):
        plan([b, nextbar])


def test_bounded_max_input_not_relaxed_by_ingress_snapshot():
    b = source()
    with pytest.raises(ValueError, match="bounded"):
        plan([b] * 253)
