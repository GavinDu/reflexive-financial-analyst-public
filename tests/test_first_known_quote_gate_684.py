"""#684: first-known, not bar-close, post-order quote selection guards."""
from __future__ import annotations

from copy import deepcopy

import pytest

from reflexive.research.paper_first_known_quote_gate import (
    FirstKnownQuote,
    select_first_known_quote,
)

DECISION = "2026-11-25T21:00:00+00:00"
SUBMIT = "2026-11-25T21:00:01+00:00"
CUTOFF = "2026-11-25T21:10:00+00:00"


def quote(**changes):
    base = {"instrument": "SPY", "venue": "ARCX", "session_id": "20261125-regular",
                "source_id": "Q1", "source_sha256": "a"*64,
                "observed_at": "2026-11-25T21:00:02+00:00",
                "first_known_at": "2026-11-25T21:00:03+00:00",
                "bid": 100.0, "ask": 100.02, "bid_size": 50.0, "ask_size": 60.0,
                "venue_open": True, "firm": True}
    base.update(changes)
    return FirstKnownQuote(**base)


def select(quotes, **changes):
    base = {"quotes": quotes, "instrument": "SPY", "venue": "ARCX",
                "session_id": "20261125-regular", "source_calendar_sha256": "b"*64,
                "decision_asof": DECISION, "submitted_at": SUBMIT, "replay_asof": CUTOFF}
    base.update(changes)
    return select_first_known_quote(**base)


def test_valid_quote_produces_source_only_not_fill_or_authorization():
    r = select([quote()])
    assert r["status"] == "first_known_quote_admissible_research_only"
    assert r["selected_quote"]["source_id"] == "Q1"
    assert r["execution_performed"] is False
    for flag in ("original_source_first_known_attested", "venue_session_attested",
                 "broker_ack_or_fill_attested", "tradable_execution_timing_verified",
                 "bar_end_fills_are_causal", "broker_execution_allowed", "promotion_authorized"):
        assert r[flag] is False


def test_first_arrival_selected_even_when_later_quote_has_better_price():
    early = quote(source_id="early", ask=104.0)
    late = quote(source_id="later", first_known_at="2026-11-25T21:00:05+00:00",
                 observed_at="2026-11-25T21:00:04+00:00", ask=100.01)
    assert select([late, early])["selected_quote"]["source_id"] == "early"


def test_order_of_supplied_quotes_cannot_change_result_or_hash():
    a = quote(source_id="a")
    b = quote(source_id="b", observed_at="2026-11-25T21:00:04+00:00",
              first_known_at="2026-11-25T21:00:05+00:00")
    assert select([a, b]) == select([b, a])


def test_future_added_quotes_do_not_change_previous_asof_result_or_hash():
    known = quote()
    future = quote(source_id="future", observed_at="2026-11-25T21:12:00+00:00",
                   first_known_at="2026-11-25T21:12:01+00:00", ask=1.0, bid=1.0)
    baseline = select([known]); updated = select([future, known])
    assert baseline == updated


def test_future_quote_only_cannot_backfill():
    future = quote(first_known_at="2026-11-25T21:10:01+00:00")
    r = select([future])
    assert r["status"] == "no_fill_no_post_order_quote"
    assert r["selected_quote"] is None


@pytest.mark.parametrize("field,value", [
    ("observed_at", SUBMIT), ("first_known_at", SUBMIT),
    ("observed_at", "2026-11-25T20:59:00+00:00"),
])
def test_preorder_or_same_instant_quotes_never_become_actionable(field, value):
    changes={field:value}
    if field == "observed_at" and value == SUBMIT:
        changes["first_known_at"]="2026-11-25T21:00:02+00:00"
    if field == "observed_at" and value.startswith("2026-11-25T20"):
        changes["first_known_at"]="2026-11-25T21:00:03+00:00"
    if field == "first_known_at":
        changes["observed_at"]="2026-11-25T21:00:00+00:00"
    assert select([quote(**changes)])["selected_quote"] is None


def test_equal_first_known_source_instants_are_inconclusive_not_cherrypicked():
    a=quote(source_id="A", ask=100.02)
    b=quote(source_id="B", ask=101.0)
    r=select([a,b])
    assert r["status"] == "inconclusive_same_instant_sources"
    assert r["selected_quote"] is None


@pytest.mark.parametrize("field,state,reason", [
    ("venue_open", False, "no_fill_venue_closed_or_halted"),
    ("firm", False, "inconclusive_nonfirm_quote"),
])
def test_halt_or_nonfirm_first_quote_not_skipped_for_later_favorable_quote(field,state,reason):
    first=quote(**{field:state})
    later=quote(source_id="L", observed_at="2026-11-25T21:00:04+00:00",
                first_known_at="2026-11-25T21:00:05+00:00", bid=50.0, ask=50.1)
    r=select([first,later]);assert r["status"]==reason and r["selected_quote"] is None


@pytest.mark.parametrize("field,bad", [
    ("instrument", "QQQ"), ("venue", "XNAS"), ("session_id", "other")
])
def test_known_cross_instrument_venue_or_session_is_denied(field,bad):
    with pytest.raises(ValueError, match="incompatible"):
        select([quote(**{field:bad})])


def test_duplicate_known_source_identity_is_denied():
    with pytest.raises(ValueError, match="duplicate"):
        select([quote(),quote()])


@pytest.mark.parametrize("field,bad", [
    ("source_sha256", "X"*64), ("venue_open", 1), ("firm", 1),
    ("bid", -1.0), ("ask", float("nan")), ("bid_size", True),
    ("ask_size", "60"), ("ask", 99.0),
    ("first_known_at", "2026-11-25T20:59:00+00:00"),
    ("first_known_at", "2026-11-25T21:00:03.123456789+00:00"),
    ("first_known_at", "2026-11-25T21:00:03"),
])
def test_malformed_quote_rejected_at_admission(field,bad):
    with pytest.raises(ValueError): quote(**{field:bad})


@pytest.mark.parametrize("field,bad", [
    ("decision_asof", "2026-11-25T21:00:04+00:00"),
    ("submitted_at", "2026-11-25T21:11:00+00:00"),
    ("source_calendar_sha256", "fake"),
    ("quotes", (quote(),)),
    ("instrument", "QQQ"),
])
def test_invalid_schedule_and_boundaries_rejected(field,bad):
    with pytest.raises(ValueError):
        if field == "quotes":
            select_first_known_quote(
                quotes=bad, instrument="SPY", venue="ARCX",
                session_id="20261125-regular", source_calendar_sha256="b"*64,
                decision_asof=DECISION, submitted_at=SUBMIT, replay_asof=CUTOFF,
            )
        else:
            select([quote()], **{field:bad})


def test_inputs_not_mutated_and_empty_list_is_no_fill():
    original=[quote()]; copy=deepcopy(original)
    select(original)
    assert original == copy
    assert select([])["selected_quote"] is None


def test_limit_is_explicit_and_fail_closed():
    with pytest.raises(ValueError,match="bounded"):
        select([quote()]*4097)


def test_offset_equivalence_and_only_microseconds_supported():
    q=quote(observed_at="2026-11-25T16:00:02-05:00",
            first_known_at="2026-11-25T16:00:03-05:00")
    assert select([q])["selected_quote"]["first_known_at"]=="2026-11-25T21:00:03+00:00"
