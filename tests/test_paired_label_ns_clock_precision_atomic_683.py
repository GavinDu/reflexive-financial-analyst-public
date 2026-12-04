"""#683: disallow lossy nanosecond source clocks in OOS research pairing."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime

import pytest

from reflexive.research.hidden.paired_post_decision_labels import (
    _timestamp,
    validate_paired_post_decision_labels,
)


def _label() -> dict:
    return {
        "schema": "rfa/research-post-decision-eod-label/1",
        "instrument": "GLD", "horizon_elapsed_observed_sessions": 5,
        "decision_source_id": "source-decision", "decision_source_session": "2026-11-25",
        "entry_source_id": "source-entry", "entry_source_session": "2026-11-27",
        "exit_source_id": "source-exit", "exit_source_session": "2026-12-04",
        "decision_source_bar_close_at": "2026-11-25T21:00:00+00:00",
        "decision_source_bar_first_available_at": "2026-11-25T21:05:00+00:00",
        "decision_asof": "2026-11-25T21:05:00+00:00",
        "entry_observed_at": "2026-11-27T18:00:00+00:00",
        "entry_first_available_at": "2026-11-27T18:05:00+00:00",
        "exit_observed_at": "2026-12-04T21:00:00+00:00",
        "exit_first_available_at": "2026-12-04T21:05:00+00:00",
        "entry_price": 105.0, "exit_price": 115.0,
        "gross_price_to_price_return": 115.0 / 105.0 - 1,
        "source_calendar_sha256": "a" * 64,
        "n_used_local_source_receipts": 7,
        "used_local_source_receipts_sha256": "b" * 64,
        "source_observation_not_executable_fill": True,
        "original_vendor_pit_attested": False,
        "fees_and_slippage_applied": False,
        "broker_execution_allowed": False,
        "promotion_authorized": False,
    }


def _pair(label: dict) -> dict:
    return validate_paired_post_decision_labels([label], [deepcopy(label)])


def test_source_receipt_known_after_decision_by_800ns_must_not_pass():
    label = _label()
    label["decision_source_bar_first_available_at"] = "2026-11-25T21:05:00.123456900+00:00"
    label["decision_asof"] = "2026-11-25T21:05:00.123456100+00:00"
    # Python's built-in datetime parser truncates both clocks to the same microsecond.
    assert datetime.fromisoformat(label["decision_asof"]) == datetime.fromisoformat(
        label["decision_source_bar_first_available_at"]
    )
    with pytest.raises(ValueError, match="precision|microsecond"):
        _pair(label)


def test_exit_source_observed_after_declared_availability_by_500ns_is_rejected():
    label = _label()
    label["exit_observed_at"] = "2026-12-04T21:05:00.123456900+00:00"
    label["exit_first_available_at"] = "2026-12-04T21:05:00.123456400+00:00"
    with pytest.raises(ValueError, match="precision|microsecond"):
        _pair(label)


@pytest.mark.parametrize("field,nanosecond_time", [
    ("decision_source_bar_close_at", "2026-11-25T21:00:00.123456789+00:00"),
    ("decision_source_bar_first_available_at", "2026-11-25T21:04:59.123456789+00:00"),
    ("decision_asof", "2026-11-25T21:05:00.123456789+00:00"),
    ("entry_observed_at", "2026-11-27T18:00:00.123456789+00:00"),
    ("entry_first_available_at", "2026-11-27T18:05:00.123456789+00:00"),
    ("exit_observed_at", "2026-12-04T21:00:00.123456789+00:00"),
    ("exit_first_available_at", "2026-12-04T21:05:00.123456789+00:00"),
])
def test_each_of_seven_source_clocks_rejects_submicrosecond_values(field, nanosecond_time):
    row = _label()
    row[field] = nanosecond_time
    with pytest.raises(ValueError, match="precision|microsecond"):
        _pair(row)


@pytest.mark.parametrize("suffix", [
    ".123456789+00:00", ",123456789+00:00", ".123456789Z",
])
def test_timestamp_parser_rejects_both_decimal_separators_and_utc_z(suffix):
    with pytest.raises(ValueError, match="precision|microsecond"):
        _timestamp("2026-11-25T21:05:00" + suffix, "decision_asof")


def test_six_digit_utc_offset_timestamp_preserved_exactly():
    value = "2026-11-25T16:05:00.123456-05:00"
    instant = _timestamp(value, "decision_asof")
    assert instant.isoformat() == "2026-11-25T21:05:00.123456+00:00"


def test_original_plain_research_source_clocks_still_match_without_authority():
    row = _label()
    result = _pair(row)
    assert result["n_paired_folds"] == 1
    assert result["original_vendor_pit_attested"] is False
    assert result["broker_execution_allowed"] is False
