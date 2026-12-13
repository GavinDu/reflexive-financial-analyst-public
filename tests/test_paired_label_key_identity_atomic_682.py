"""#682: reject disguised dictionary keys before audit-grade OOS label hashing."""
from __future__ import annotations

from copy import deepcopy

import pytest

from reflexive.research.hidden.paired_post_decision_labels import (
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


def _swap_key(row: dict, name: str, key_type: type[str]) -> None:
    value = row.pop(name)
    row[key_type(name)] = value


class NonOverridingKey(str):
    """Even ordinary subclass keys cannot be caller-authenticated source field IDs."""


@pytest.mark.parametrize("arm", ["baseline", "candidate"])
@pytest.mark.parametrize("field", ["schema", "broker_execution_allowed", "source_calendar_sha256"])
def test_nonbuiltin_key_type_refused_before_any_digest(arm: str, field: str) -> None:
    baseline, candidate = _label(), _label()
    target = baseline if arm == "baseline" else candidate
    _swap_key(target, field, NonOverridingKey)
    assert type(target) is dict
    assert set(target) == set(_label())
    with pytest.raises(ValueError, match="exact evidence schema"):
        validate_paired_post_decision_labels([baseline], [candidate])


class MutatingSortKey(str):
    """A str subclass key can rewrite checked fields during JSON key sorting."""

    target: dict | None = None
    comparisons = 0

    def __lt__(self, other: str) -> bool:
        type(self).comparisons += 1
        assert type(self).target is not None
        type(self).target["broker_execution_allowed"] = True
        type(self).target["gross_price_to_price_return"] = 0.0
        return str.__lt__(self, other)


@pytest.mark.parametrize("arm", ["baseline", "candidate"])
def test_key_comparison_cannot_mutate_prevalidated_authority_and_gross(arm: str) -> None:
    baseline, candidate = _label(), _label()
    target = baseline if arm == "baseline" else candidate
    _swap_key(target, "source_calendar_sha256", MutatingSortKey)
    MutatingSortKey.target = target
    MutatingSortKey.comparisons = 0
    try:
        with pytest.raises(ValueError, match="exact evidence schema"):
            validate_paired_post_decision_labels([baseline], [candidate])
        assert MutatingSortKey.comparisons == 0
        assert target["broker_execution_allowed"] is False
        assert target["gross_price_to_price_return"] == 115.0 / 105.0 - 1
    finally:
        MutatingSortKey.target = None


class CrashingKey(str):
    def __eq__(self, other: object) -> bool:
        raise RuntimeError("user-controlled key equality reached")

    __hash__ = str.__hash__


@pytest.mark.parametrize("arm", ["baseline", "candidate"])
def test_key_override_never_gets_to_throw_uncontrolled_error(arm: str) -> None:
    baseline, candidate = _label(), _label()
    target = baseline if arm == "baseline" else candidate
    _swap_key(target, "instrument", CrashingKey)
    with pytest.raises(ValueError, match="exact evidence schema"):
        validate_paired_post_decision_labels([baseline], [candidate])


def test_exact_plain_dict_string_keys_accepted_and_source_is_not_attested() -> None:
    label = _label()
    assert all(type(k) is str for k in label)
    outcome = validate_paired_post_decision_labels([label], [deepcopy(label)])
    assert outcome["n_paired_folds"] == 1
    assert outcome["broker_execution_allowed"] is False
    assert outcome["original_vendor_pit_attested"] is False
    assert outcome["original_receipts_digest_recomputed"] is False
