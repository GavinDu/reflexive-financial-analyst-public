"""EPIC #538: numeric price-return floor and claimed schema scalar are nonforgeable."""
from __future__ import annotations

import json
from copy import deepcopy

import pytest

from reflexive.research.hidden.paired_post_decision_labels import (
    validate_paired_post_decision_labels,
)


def _label(*, entry_price=105.0, exit_price=115.0):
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
        "entry_price": entry_price, "exit_price": exit_price,
        "gross_price_to_price_return": exit_price / entry_price - 1,
        "source_calendar_sha256": "a" * 64,
        "n_used_local_source_receipts": 7,
        "used_local_source_receipts_sha256": "b" * 64,
        "source_observation_not_executable_fill": True,
        "original_vendor_pit_attested": False,
        "fees_and_slippage_applied": False,
        "broker_execution_allowed": False,
        "promotion_authorized": False,
    }


class ForgedSchema(str):
    def __eq__(self, other):
        return other == "rfa/research-post-decision-eod-label/1"

    def __ne__(self, other):
        return not self.__eq__(other)


@pytest.mark.parametrize("arm", ["baseline", "candidate"])
def test_forged_underlying_schema_content_denied(arm):
    original = _label()
    forged = deepcopy(original)
    forged["schema"] = ForgedSchema("malicious/observed-label/999")
    assert forged["schema"] == original["schema"]
    assert json.loads(json.dumps(forged))["schema"] != original["schema"]
    a, b = [original], [deepcopy(original)]
    if arm == "baseline":
        a = [forged]
    else:
        b = [forged]
    with pytest.raises(ValueError, match="schema"):
        validate_paired_post_decision_labels(a, b)


@pytest.mark.parametrize("arm", ["baseline", "candidate"])
def test_even_matching_string_subclass_schema_denied(arm):
    original = _label()
    forged = deepcopy(original)
    forged["schema"] = ForgedSchema(original["schema"])
    a, b = [original], [deepcopy(original)]
    if arm == "baseline":
        a = [forged]
    else:
        b = [forged]
    with pytest.raises(ValueError, match="schema"):
        validate_paired_post_decision_labels(a, b)


@pytest.mark.parametrize("invalid", [-1.0, -1.0000000000001, -1.0000000000005])
def test_positive_prices_cannot_declare_100_percent_or_more_gross_loss(invalid):
    row = _label(entry_price=1.0, exit_price=1e-14)
    row["gross_price_to_price_return"] = invalid
    with pytest.raises(ValueError, match="gross return"):
        validate_paired_post_decision_labels([row], [deepcopy(row)])


def test_genuine_near_total_loss_remains_admissible_research_only():
    row = _label(entry_price=1.0, exit_price=1e-14)
    assert -1.0 < row["gross_price_to_price_return"] < 0
    report = validate_paired_post_decision_labels([row], [deepcopy(row)])
    assert report["n_paired_folds"] == 1
    assert report["economic_alpha_verified"] is False
    assert report["broker_execution_allowed"] is False


def test_ordinary_typed_schema_source_digest_stable_and_inputs_preserved():
    row = _label()
    before = deepcopy(row)
    a = validate_paired_post_decision_labels([row], [deepcopy(row)])
    b = validate_paired_post_decision_labels([deepcopy(row)], [deepcopy(row)])
    assert a["folds_sha256"] == b["folds_sha256"]
    assert row == before
    assert a["original_receipts_digest_recomputed"] is False


def test_both_arms_can_agree_on_same_invalid_serialized_schema_before_guard():
    row = _label()
    row["schema"] = ForgedSchema("malicious/observed-label/999")
    # Both claimed arms agree byte-for-byte, but their schema is not an allowed research label.
    with pytest.raises(ValueError, match="schema"):
        validate_paired_post_decision_labels([row], [deepcopy(row)])
