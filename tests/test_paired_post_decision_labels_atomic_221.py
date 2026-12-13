"""Atomic #221: pairing research labels cannot cherry-pick source return windows."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta

import pytest

from reflexive.research.hidden.paired_post_decision_labels import (
    validate_paired_post_decision_labels,
)


def _label(*, instrument="GLD", decision="2026-11-25T21:05:00+00:00",
           entry="2026-11-27T18:00:00+00:00", exit_at="2026-12-04T21:00:00+00:00",
           entry_price=105.0, exit_price=115.0):
    decision_dt = datetime.fromisoformat(decision)
    entry_dt = datetime.fromisoformat(entry)
    exit_dt = datetime.fromisoformat(exit_at)
    return {
        "schema": "rfa/research-post-decision-eod-label/1",
        "instrument": instrument,
        "horizon_elapsed_observed_sessions": 5,
        "decision_source_id": "source-decision", "decision_source_session": decision_dt.date().isoformat(),
        "entry_source_id": "source-entry", "entry_source_session": entry_dt.date().isoformat(),
        "exit_source_id": "source-exit", "exit_source_session": exit_dt.date().isoformat(),
        "decision_source_bar_close_at": (decision_dt-timedelta(minutes=5)).isoformat(),
        "decision_source_bar_first_available_at": decision_dt.isoformat(),
        "decision_asof": decision_dt.isoformat(),
        "entry_observed_at": entry_dt.isoformat(),
        "entry_first_available_at": (entry_dt+timedelta(minutes=5)).isoformat(),
        "exit_observed_at": exit_dt.isoformat(),
        "exit_first_available_at": (exit_dt+timedelta(minutes=5)).isoformat(),
        "entry_price": entry_price, "exit_price": exit_price,
        "gross_price_to_price_return": exit_price/entry_price-1,
        "source_calendar_sha256": "a"*64,
        "n_used_local_source_receipts": 7,
        "used_local_source_receipts_sha256": "b"*64,
        "source_observation_not_executable_fill": True,
        "original_vendor_pit_attested": False,
        "fees_and_slippage_applied": False,
        "broker_execution_allowed": False,
        "promotion_authorized": False,
    }


def _second():
    return _label(decision="2026-11-27T18:05:00+00:00",
                  entry="2026-11-30T21:00:00+00:00", exit_at="2026-12-08T21:00:00+00:00",
                  entry_price=103.0, exit_price=120.0)


def test_identical_source_labels_are_paired_without_trading_authority():
    a = _label()
    out = validate_paired_post_decision_labels([a], [deepcopy(a)])
    assert out["n_paired_folds"] == 1
    assert len(out["folds_sha256"]) == 64
    assert out["n_overlapping_within_instrument_folds"] == 0
    assert out["matched_local_observation_labels"] is True
    for k in ("independent_fold_samples_attested", "original_vendor_pit_attested",
              "verified_broker_fills", "economic_alpha_verified", "broker_execution_allowed",
              "original_receipts_digest_recomputed", "venue_calendar_source_independently_verified",
              "promotion_authorized", "fees_and_slippage_applied"):
        assert out[k] is False


def test_order_invariant_hash_and_nonmutation():
    first, second = _label(), _second()
    a = [first, second]
    b = [deepcopy(second), deepcopy(first)]
    before_a, before_b = deepcopy(a), deepcopy(b)
    one = validate_paired_post_decision_labels(a, b)
    two = validate_paired_post_decision_labels(list(reversed(a)), list(reversed(b)))
    assert one == two
    assert a == before_a and b == before_b
    assert one["n_overlapping_within_instrument_folds"] == 1
    assert one["independent_fold_samples_attested"] is False


@pytest.mark.parametrize("field,bad", [
    ("entry_price", "105"), ("entry_price", True), ("entry_price", -1),
    ("entry_price", float("nan")), ("exit_price", float("inf")),
    ("gross_price_to_price_return", 0.0),
    ("decision_asof", "2026-11-25T21:05:00"),
    ("entry_observed_at", "2026-11-25T21:00:00+00:00"),
    ("entry_first_available_at", "2026-12-06T21:00:00+00:00"),
    ("exit_first_available_at", "2026-12-03T21:00:00+00:00"),
    ("decision_source_bar_first_available_at", "2026-11-26T21:00:00+00:00"),
    ("entry_source_session", "2026-11-25"),
    ("horizon_elapsed_observed_sessions", True),
    ("horizon_elapsed_observed_sessions", 4),
    ("n_used_local_source_receipts", 6),
    ("source_calendar_sha256", "not-a-sha256"),
    ("source_observation_not_executable_fill", False),
    ("original_vendor_pit_attested", True),
    ("broker_execution_allowed", True),
    ("fees_and_slippage_applied", True),
    ("promotion_authorized", True),
])
def test_invalid_or_forged_observation_label_fails_closed(field, bad):
    sample = _label()
    sample[field] = bad
    with pytest.raises(ValueError):
        validate_paired_post_decision_labels([sample], [deepcopy(sample)])


@pytest.mark.parametrize("field,new", [
    ("entry_source_id", "better-price-entry"),
    ("exit_source_id", "different-exit"),
    ("entry_price", 100.0),
    ("source_calendar_sha256", "c"*64),
    ("used_local_source_receipts_sha256", "c"*64),
    ("entry_first_available_at", "2026-11-27T18:06:00+00:00"),
    ("exit_first_available_at", "2026-12-04T21:06:00+00:00"),
])
def test_different_source_observation_baseline_and_candidate_rejected(field, new):
    baseline = _label()
    candidate = deepcopy(baseline)
    candidate[field] = new
    if field == "entry_price":
        candidate["gross_price_to_price_return"] = candidate["exit_price"] / new - 1
    with pytest.raises(ValueError, match="evidence differs"):
        validate_paired_post_decision_labels([baseline], [candidate])


def test_missing_and_extra_folds_not_silently_intersected():
    first, other = _label(), _second()
    with pytest.raises(ValueError, match="unmatched"):
        validate_paired_post_decision_labels([first, other], [first])
    with pytest.raises(ValueError, match="unmatched"):
        validate_paired_post_decision_labels([first], [first, other])


def test_duplicate_fold_identity_and_overlarge_input_rejected():
    row = _label()
    with pytest.raises(ValueError, match="duplicate"):
        validate_paired_post_decision_labels([row, deepcopy(row)], [row, deepcopy(row)])
    with pytest.raises(ValueError, match="bounded"):
        validate_paired_post_decision_labels([row]*4097, [row])


def test_extra_authority_field_and_missing_receipt_fields_rejected():
    row = _label()
    row["live_broker_approved"] = True
    with pytest.raises(ValueError, match="exact evidence schema"):
        validate_paired_post_decision_labels([row], [row])
    del row["live_broker_approved"]
    del row["exit_source_id"]
    with pytest.raises(ValueError, match="exact evidence schema"):
        validate_paired_post_decision_labels([row], [row])


def test_source_folds_from_different_instruments_never_coalesce():
    one = _label(instrument="GLD")
    two = _label(instrument="BTC-USD")
    with pytest.raises(ValueError, match="unmatched"):
        validate_paired_post_decision_labels([one], [two])


def test_paired_audit_hash_binds_actual_gross_observation_not_just_receipt_names():
    original = _label()
    altered = _label(entry_price=104.0)
    a = validate_paired_post_decision_labels([original], [deepcopy(original)])
    b = validate_paired_post_decision_labels([altered], [deepcopy(altered)])
    assert a["folds_sha256"] != b["folds_sha256"]


def test_legitimate_measured_zero_observed_return_is_valid_evidence():
    row = _label(entry_price=100.0, exit_price=100.0)
    result = validate_paired_post_decision_labels([row], [deepcopy(row)])
    assert result["n_paired_folds"] == 1
    assert result["original_receipts_digest_recomputed"] is False


def test_declared_receipt_sha_alone_cannot_attest_source_truth():
    original = _label()
    revalued = _label(entry_price=104.0)
    # The fixture intentionally does NOT recalculate the claimed digest.
    # Two arms declaring the same newly modeled price match structurally,
    # but this matcher must never grant custody/source-truth authority.
    assert original["used_local_source_receipts_sha256"] == revalued[
        "used_local_source_receipts_sha256"
    ]
    report = validate_paired_post_decision_labels([revalued], [deepcopy(revalued)])
    assert report["original_receipts_digest_recomputed"] is False
    assert report["venue_calendar_source_independently_verified"] is False
    assert report["original_vendor_pit_attested"] is False
