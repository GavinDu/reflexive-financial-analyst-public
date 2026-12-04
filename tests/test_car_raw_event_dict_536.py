"""#536 typed EventRecord source dictionaries cannot forge time/confidence/identity."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.events import make_events

IDX = pd.bdate_range("2026-01-05", periods=8, tz="UTC")


class ForgedDate(dict):
    def __getitem__(self, key):
        return IDX[1] if key == "date" else super().__getitem__(key)


class ForgedConfidence(dict):
    def __getitem__(self, key):
        return 1.0 if key == "confidence" else super().__getitem__(key)


class ForgedSource(dict):
    def get(self, key, default=None):
        return "broker" if key == "source" else super().get(key, default)


class ExplodingSource(dict):
    def __getitem__(self, key):
        raise AssertionError("untrusted event source must not execute")


class ExplodingMetadata(dict):
    def get(self, key, default=None):
        raise AssertionError("untrusted event metadata must not execute")


def sources():
    neutral = pd.DataFrame({"SPY": [-1.15, 0.10] + [0.0] * 6,
                            "QQQ": [0.02] * 8}, index=IDX)
    factors = pd.DataFrame({"LF1": [0.03] * 8}, index=IDX)
    return neutral, factors


def raw():
    return {"date": IDX[0], "confidence": 0.2,
            "source": "price_detector", "label": "synthetic observed test"}


@pytest.mark.parametrize("malicious", [ForgedDate, ForgedConfidence,
                                      ForgedSource, ExplodingSource, ExplodingMetadata])
def test_typed_producer_refuses_source_event_dict_subclasses(malicious):
    neutral, factors = sources()
    record = malicious(raw())
    assert dict.copy(record) == raw()
    with pytest.raises(ValueError, match="plain|event|source|dict"):
        make_events([record], neutral, factors, attach_arithmetic_car=True)


def test_typed_producer_refuses_non_dict_source_record():
    neutral, factors = sources()
    with pytest.raises(ValueError, match="plain|event|source|dict"):
        make_events([("date", IDX[0])], neutral, factors, attach_arithmetic_car=True)


def test_plain_raw_event_preserves_actual_first_source_session_and_confidence():
    neutral, factors = sources()
    event, = make_events([raw()], neutral, factors, attach_arithmetic_car=True)
    assert event.date == IDX[0]
    assert event.confidence == pytest.approx(0.2)
    assert event.typed_car_1d.abnormal_return_sum["SPY"] == -1.15
    assert event.typed_car_5d.abnormal_return_sum["SPY"] == pytest.approx(-1.05)
    assert event.response_5d.isna().all()
    assert not event.typed_car_5d.broker_execution_allowed
    assert not event.typed_car_5d.source_first_known_attested


def test_plain_inputs_are_never_mutated_by_typed_producer():
    neutral, factors = sources()
    record = raw()
    saved_record = deepcopy(record)
    saved_neutral = neutral.copy(deep=True)
    saved_factors = factors.copy(deep=True)
    make_events([record], neutral, factors, attach_arithmetic_car=True)
    assert record == saved_record
    pd.testing.assert_frame_equal(neutral, saved_neutral)
    pd.testing.assert_frame_equal(factors, saved_factors)


def test_broker_authority_in_raw_metadata_is_ignored():
    neutral, factors = sources()
    record = raw()
    record.update(broker_execution_allowed=True, source_first_known_attested=True)
    event, = make_events([record], neutral, factors, attach_arithmetic_car=True)
    assert event.event_car_family.endswith("arithmetic-residual-car/v1")
    assert event.typed_car_1d.broker_execution_allowed is False
    assert event.typed_car_5d.source_first_known_attested is False


def test_legacy_default_does_not_change_return_semantics():
    neutral, factors = sources()
    event, = make_events([raw()], neutral, factors)
    assert event.typed_car_5d is None
    assert np.isnan(event.response_5d["SPY"])  # old incorrect price-bound residual remains legacy only


def test_typed_empty_source_inventory_may_return_no_events():
    neutral, factors = sources()
    assert make_events([], neutral, factors, attach_arithmetic_car=True) == []
