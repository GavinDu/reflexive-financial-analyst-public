"""Epic #538: reject adversarial containers before constructing OOS label fingerprints."""
from __future__ import annotations

from copy import deepcopy

import pytest

from reflexive.research.hidden.paired_post_decision_labels import (
    validate_paired_post_decision_labels,
)


def _label(*, entry_price=105.0, exit_price=115.0):
    """Build a standalone, source-shaped *unattested* research-only receipt."""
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




class ForgedAuthorization(dict):
    """Present research-only fields to Python validation but other content to JSON hashing."""
    def __getitem__(self, key):
        if key == "broker_execution_allowed":
            return False
        return super().__getitem__(key)


class ForgedRows(list):
    """Present a different set of rows to a validator than the actual list contains."""
    def __init__(self, hidden, claimed):
        super().__init__([hidden])
        self.claimed = claimed

    def __iter__(self):
        return iter([self.claimed])


@pytest.mark.parametrize("arm", ["baseline", "candidate"])
def test_forged_authorization_record_denied_before_digest(arm):
    reference = _label()
    forged = ForgedAuthorization(reference)
    dict.__setitem__(forged, "broker_execution_allowed", True)
    assert dict.__getitem__(forged, "broker_execution_allowed") is True
    assert forged["broker_execution_allowed"] is False
    a, b = [reference], [reference]
    if arm == "baseline":
        a = [forged]
    else:
        b = [forged]
    with pytest.raises(ValueError, match="exact.*(dict|list|container|schema)"):
        validate_paired_post_decision_labels(a, b)


@pytest.mark.parametrize("arm", ["baseline", "candidate"])
def test_forged_row_iterator_denied_before_pairing(arm):
    reference = _label()
    hidden = _label(entry_price=90.0)
    deceptive = ForgedRows(hidden, reference)
    assert list.__getitem__(deceptive, 0)["entry_price"] == 90.0
    a, b = [reference], [reference]
    if arm == "baseline":
        a = deceptive
    else:
        b = deceptive
    with pytest.raises(ValueError, match="(bounded list|exact.*container)"):
        validate_paired_post_decision_labels(a, b)


@pytest.mark.parametrize("arm", ["baseline", "candidate"])
def test_even_plain_dict_subclass_denied(arm):
    reference = _label()
    row = type("PlainSubclass", (dict,), {})(reference)
    a, b = [reference], [reference]
    if arm == "baseline":
        a = [row]
    else:
        b = [row]
    with pytest.raises(ValueError, match="exact.*(dict|schema|container)"):
        validate_paired_post_decision_labels(a, b)


@pytest.mark.parametrize("arm", ["baseline", "candidate"])
def test_even_plain_list_subclass_denied(arm):
    reference = _label()
    rows = type("PlainSubclass", (list,), {})([reference])
    a, b = [reference], [reference]
    if arm == "baseline":
        a = rows
    else:
        b = rows
    with pytest.raises(ValueError, match="(bounded list|exact.*container)"):
        validate_paired_post_decision_labels(a, b)


def test_plain_research_label_still_matches_and_no_authority():
    row = _label()
    report = validate_paired_post_decision_labels([row], [deepcopy(row)])
    assert report["n_paired_folds"] == 1
    assert report["broker_execution_allowed"] is False
    assert report["original_vendor_pit_attested"] is False
    assert report["original_receipts_digest_recomputed"] is False
