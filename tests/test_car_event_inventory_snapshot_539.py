"""Typed CAR producer must use one ingress snapshot of raw event identity/metadata.

These tests execute the real CAR algorithm. A wrapper mutates only external caller
owned event inputs at a deterministic point during the actual H1 calculation.
"""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden import events as mod


DATES = pd.bdate_range('2026-01-05', periods=8, tz='UTC')


def fixtures():
    residuals = pd.DataFrame({'SPY': [-1.15, 0.1] + [0.0] * 6,
                              'QQQ': [0.02] * 8}, index=DATES)
    factors = pd.DataFrame({'LF1': [0.1] * 8}, index=DATES)
    rows = [{'date': DATES[0], 'source': 'price_detector',
             'label': 'original observed shock', 'event_type': 'price_shock',
             'confidence': 0.2}]
    return residuals, factors, rows


def instrument_after_ingress(monkeypatch, mutate):
    residuals, factors, raw_events = fixtures()
    baseline = mod.make_events(deepcopy(raw_events), residuals, factors,
                               attach_arithmetic_car=True)
    real = mod.cumulative_arithmetic_event_residual
    calls = []

    def wrapped(*args, **kwargs):
        if not calls:
            calls.append(True)
            mutate(raw_events)
        return real(*args, **kwargs)

    with monkeypatch.context() as ctx:
        ctx.setattr(mod, 'cumulative_arithmetic_event_residual', wrapped)
        observed = mod.make_events(raw_events, residuals, factors,
                                   attach_arithmetic_car=True)
    assert calls == [True]
    return baseline, observed, raw_events


@pytest.mark.parametrize('key,new_value', [
    ('label', 'fabricated revised headline'),
    ('event_type', 'fabricated_broker_fill'),
    ('date', DATES[1]),
    ('confidence', 1.0),
    ('source', 'unverified_broker'),
])
def test_mutating_caller_event_during_real_car_cannot_rewrite_record(monkeypatch, key, new_value):
    before, after, raw = instrument_after_ingress(
        monkeypatch, lambda e: e[0].__setitem__(key, new_value))
    assert len(before) == len(after) == 1
    actual, expected = after[0], before[0]
    assert actual.date == expected.date
    assert actual.label == expected.label
    assert actual.event_type == expected.event_type
    assert actual.confidence == expected.confidence
    assert actual.source == expected.source
    assert actual.event_id == expected.event_id
    pd.testing.assert_series_equal(actual.typed_car_1d.abnormal_return_sum,
                                   expected.typed_car_1d.abnormal_return_sum)
    pd.testing.assert_series_equal(actual.typed_car_5d.abnormal_return_sum,
                                   expected.typed_car_5d.abnormal_return_sum)
    assert raw[0][key] == new_value


def test_mutating_outer_event_list_cannot_create_duplicate_observation(monkeypatch):
    def append_duplicate(rows):
        rows.append(dict(rows[0]))
    before, after, source = instrument_after_ingress(monkeypatch, append_duplicate)
    assert len(source) == 2  # the external concurrent mutation really occurred
    assert len(before) == len(after) == 1
    assert after[0].event_id == before[0].event_id


def test_mutating_outer_event_list_cannot_erase_admitted_observation(monkeypatch):
    def clear_source(rows):
        rows.clear()
    before, after, source = instrument_after_ingress(monkeypatch, clear_source)
    assert source == []
    assert len(before) == len(after) == 1
    assert after[0].date == before[0].date


def test_source_mutated_before_ingress_must_be_visible():
    residuals, factors, records = fixtures()
    records[0]['label'] = 'genuine later revision before ingress'
    records[0]['confidence'] = 0.4
    (event,) = mod.make_events(records, residuals, factors, attach_arithmetic_car=True)
    assert event.label == 'genuine later revision before ingress'
    assert event.confidence == pytest.approx(0.4)
    assert event.date == DATES[0]
    assert event.typed_car_1d.abnormal_return_sum['SPY'] == pytest.approx(-1.15)
    assert event.typed_car_5d.abnormal_return_sum['SPY'] == pytest.approx(-1.05)
    assert not event.typed_car_5d.broker_execution_allowed


def test_normal_source_nonmutation_and_legacy_backward_compatibility():
    residuals, factors, records = fixtures()
    prior = deepcopy(records)
    (event,) = mod.make_events(records, residuals, factors, attach_arithmetic_car=True)
    assert records == prior
    assert event.response_1d.isna().all() and event.response_5d.isna().all()
    (legacy,) = mod.make_events(records, residuals, factors)
    assert legacy.typed_car_5d is None
    assert np.isnan(legacy.response_5d['SPY'])


def test_bounded_plain_source_record_not_replaced_by_subclass():
    residuals, factors, records = fixtures()
    class Evil(dict):
        def get(self, k, default=None):
            raise AssertionError('untrusted metadata method')
    with pytest.raises(ValueError, match='plain source event dict'):
        mod.make_events([Evil(records[0])], residuals, factors,
                        attach_arithmetic_car=True)


def test_excessive_plain_source_metadata_is_denied_before_snapshot():
    neutral, factors, records = fixtures()
    records[0].update({f'extra_{i}': i for i in range(40)})
    with pytest.raises(ValueError, match='bounded plain source event dict'):
        mod.make_events(records, neutral, factors, attach_arithmetic_car=True)


def test_normal_multiple_distinct_source_events_preserve_order():
    neutral, factors, records = fixtures()
    records.append({**records[0], 'date': DATES[1],
                    'label': 'second observed event'})
    before = deepcopy(records)
    out = mod.make_events(records, neutral, factors, attach_arithmetic_car=True)
    assert len(out) == 2
    assert [r.date for r in out] == [DATES[0], DATES[1]]
    assert [r.label for r in out] == ['original observed shock', 'second observed event']
    assert records == before
