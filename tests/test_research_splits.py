from __future__ import annotations

import sqlite3
from hashlib import sha256

import pytest

from reflexive.research.research_splits import (
    HoldoutAccessLedger,
    make_research_data_split,
    verify_holdout_access_history,
    verify_research_data_split,
)

_PANEL = sha256(b"source panel").hexdigest()
_PROTOCOL = sha256(b"frozen research protocol").hexdigest()


def _split(**changes):
    values = {
        "split_id": "split-2026q1",
        "holdout_id": "holdout-2026q1",
        "source_panel_sha256": _PANEL,
        "exploratory_start_idx": 0,
        "exploratory_end_idx": 99,
        "validation_start_idx": 121,
        "validation_end_idx": 500,
        "holdout_start_idx": 522,
        "holdout_end_idx": 700,
        "registered_at": "2026-01-01T12:00:00Z",
    }
    values.update(changes)
    return make_research_data_split(**values)


def test_research_split_is_frozen_and_purges_both_label_horizons():
    split = _split()
    verify_research_data_split(split)
    assert split.exploratory_end_idx + 21 < split.validation_start_idx
    assert split.validation_end_idx + 21 < split.holdout_start_idx


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"validation_start_idx": 120}, "exploratory-to-validation"),
        ({"holdout_start_idx": 521}, "validation-to-holdout"),
        ({"holdout_start_idx": 400}, "ranges overlap"),
    ],
)
def test_research_split_rejects_overlap_or_unpurged_boundaries(changes, message):
    with pytest.raises(ValueError, match=message):
        _split(**changes)


def test_research_split_rejects_tampering():
    split = _split()
    altered = split.model_copy(update={"holdout_end_idx": 701})
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_research_data_split(altered)


def test_holdout_access_is_one_shot_persistent_and_hash_chained(tmp_path):
    path = tmp_path / "holdout-access.sqlite3"
    ledger = HoldoutAccessLedger(path)
    split = _split()
    receipt = ledger.record_access(
        split=split,
        protocol_sha256=_PROTOCOL,
        accessed_at="2026-01-05T12:00:00Z",
        purpose="final out-of-sample evaluation",
    )
    assert receipt.sequence == 1
    assert receipt.holdout_id == split.holdout_id

    reopened = HoldoutAccessLedger(path)
    history = reopened.history()
    assert history == [receipt]
    verify_holdout_access_history(history)

    with pytest.raises(PermissionError, match="already been accessed"):
        reopened.record_access(
            split=split,
            protocol_sha256=_PROTOCOL,
            accessed_at="2026-01-06T12:00:00Z",
            purpose="repeat final holdout evaluation",
        )


def test_holdout_access_rejects_access_before_split_registration(tmp_path):
    ledger = HoldoutAccessLedger(tmp_path / "holdout-access.sqlite3")
    with pytest.raises(PermissionError, match="before split registration"):
        ledger.record_access(
            split=_split(),
            protocol_sha256=_PROTOCOL,
            accessed_at="2025-12-31T12:00:00Z",
            purpose="premature access",
        )


def test_holdout_ledger_detects_persisted_receipt_tampering(tmp_path):
    path = tmp_path / "holdout-access.sqlite3"
    ledger = HoldoutAccessLedger(path)
    ledger.record_access(
        split=_split(),
        protocol_sha256=_PROTOCOL,
        accessed_at="2026-01-05T12:00:00Z",
        purpose="final evaluation",
    )
    connection = sqlite3.connect(path)
    try:
        connection.execute(
            "UPDATE holdout_access SET purpose = ? WHERE sequence = 1",
            ("tampered purpose",),
        )
        connection.commit()
    finally:
        connection.close()
    with pytest.raises(ValueError, match="checksum mismatch"):
        ledger.history()


def test_holdout_cannot_be_reopened_under_a_new_identifier(tmp_path):
    ledger = HoldoutAccessLedger(tmp_path / "holdout-access.sqlite3")
    original = _split()
    ledger.record_access(
        split=original,
        protocol_sha256=_PROTOCOL,
        accessed_at="2026-01-05T12:00:00Z",
        purpose="first final holdout access",
    )
    aliased = _split(
        split_id="renamed-split",
        holdout_id="renamed-holdout",
    )
    with pytest.raises(PermissionError, match="already been accessed"):
        ledger.record_access(
            split=aliased,
            protocol_sha256=_PROTOCOL,
            accessed_at="2026-01-06T12:00:00Z",
            purpose="attempted holdout alias",
        )
