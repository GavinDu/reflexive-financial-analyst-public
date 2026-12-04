"""Typed CAR source IDs must preserve, not fake, original event identity.

A generated EV-date-ordinal is only a local row key and cannot erase
supplied source-event identity or authorize duplicate upstream documents.
"""

from copy import deepcopy

import pandas as pd
import pytest

from reflexive.research.hidden.events import make_events


DATES = pd.bdate_range('2026-01-05', periods=8, tz='UTC')


def inputs():
    residuals = pd.DataFrame({'SPY': [-1.15, 0.1] + [0.0] * 6,
                              'QQQ': [0.02] * 8}, index=DATES)
    factors = pd.DataFrame({'LF1': [0.1] * 8}, index=DATES)
    raw = {'date': DATES[0], 'source': 'newsdb', 'confidence': 0.5,
           'event_type': 'macro', 'label': 'first-known research document'}
    return residuals, factors, raw


def typed(records):
    neutral, factors, _ = inputs()
    return make_events(records, neutral, factors, attach_arithmetic_car=True)


def test_duplicate_declared_source_ids_are_not_independent_evidence():
    _, _, base = inputs()
    first = {**base, 'source_event_id': 'news/provider/item-42'}
    second = {**base, 'date': DATES[1], 'source_event_id': 'news/provider/item-42'}
    with pytest.raises(ValueError, match='duplicate|source.event.id|source identity'):
        typed([first, second])


@pytest.mark.parametrize('bad', [None, True, 123, '', '  ', 'x'*129])
def test_explicit_invalid_source_event_id_must_fail_closed(bad):
    _, _, base = inputs()
    base['source_event_id'] = bad
    with pytest.raises(ValueError, match='source.event.id|source identity'):
        typed([base])


def test_distinct_same_session_documents_keep_distinct_original_ids():
    _, _, base = inputs()
    first = {**base, 'source_event_id': 'news/source-1'}
    second = {**base, 'source_event_id': 'news/source-2', 'label': 'other article'}
    saved = deepcopy([first, second])
    out = typed([first, second])
    assert len(out) == 2
    assert [e.original_source_event_id for e in out] == ['news/source-1', 'news/source-2']
    assert out[0].event_id != out[1].event_id  # generated local IDs remain unique
    assert [first, second] == saved
    assert all(e.typed_car_5d.broker_execution_allowed is False for e in out)


def test_omitted_original_id_is_unknown_not_fake_first_known_receipt():
    _, _, base = inputs()
    (event,) = typed([base])
    assert event.original_source_event_id is None
    assert event.typed_car_5d.source_first_known_attested is False


def test_legacy_default_keeps_prior_generated_record_identity():
    neutral, factors, base = inputs()
    base['source_event_id'] = 'news/provider/item-123'
    (event,) = make_events([base], neutral, factors)
    assert event.event_id == 'EV-20260105-00'
    assert event.typed_car_5d is None
    assert event.original_source_event_id is None


def test_original_additive_car_values_remain_research_only():
    _, _, base = inputs()
    base['source_event_id'] = 'news/abc'
    (event,) = typed([base])
    assert event.original_source_event_id == 'news/abc'
    assert event.typed_car_5d.abnormal_return_sum['SPY'] == pytest.approx(-1.05)
    assert event.typed_car_5d.broker_execution_allowed is False


def test_same_local_id_from_distinct_named_issuers_is_not_conflated():
    _, _, base = inputs()
    a = {**base, 'source': 'provider-A', 'source_event_id': '42'}
    b = {**base, 'source': 'provider-B', 'source_event_id': '42'}
    out = typed([a, b])
    assert len(out) == 2
    assert [e.original_source_event_id for e in out] == ['42', '42']
    assert [e.source for e in out] == ['provider-A', 'provider-B']
    assert all(e.typed_car_1d.source_first_known_attested is False for e in out)


def test_claimed_issuer_is_typed_when_explicit_source_id_is_supplied():
    _, _, base = inputs()
    base['source'] = None
    base['source_event_id'] = '42'
    with pytest.raises(ValueError, match='source identity'):
        typed([base])


def test_source_id_subclass_cannot_forge_identity():
    class Claim(str):
        def __hash__(self):
            raise AssertionError('hostile source ID hashing cannot run')
    _, _, base = inputs()
    base['source_event_id'] = Claim('source-id')
    with pytest.raises(ValueError, match='source_event_id'):
        typed([base])
