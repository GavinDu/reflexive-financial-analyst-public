from __future__ import annotations

import copy
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from reflexive.research.paper_bar_source_windows import (
    ModeledBarReceipt,
    plan_causal_bar_windows,
)


def stamp(hour: int, minute: int = 0, *, day: int = 19) -> str:
    return datetime(2026, 11, day, hour, minute, tzinfo=UTC).isoformat()


def bar(i: int = 0, **kwargs) -> ModeledBarReceipt:
    start = datetime(2026, 11, 19, 12 + 2*i, tzinfo=UTC)
    base = {'symbol': 'SPY', 'source_id': f'bar-{i}',
                'start_at': start.isoformat(),
                'end_at': (start + timedelta(seconds=45)).isoformat(),
                'first_available_at': (start + timedelta(seconds=46)).isoformat(),
                'quote_at': (start - timedelta(seconds=20)).isoformat(),
                'quote_first_available_at': (start - timedelta(seconds=10)).isoformat(),
                'halted': False, 'bid': 100.0, 'ask': 100.02, 'volume': 10000.0,
                'volatility': 0.01}
    return ModeledBarReceipt(**(base | kwargs))


def plan(bars=None, **kwargs):
    params = {'symbol': 'SPY', 'submitted_at': stamp(11), 'decision_asof': stamp(10),
                  'replay_asof': stamp(20)}
    params.update(kwargs)
    return plan_causal_bar_windows(bars if bars is not None else [bar(0), bar(1)], **params)


def test_two_complete_subsequent_source_bars_are_causal_and_read_only():
    original = [bar(0), bar(1)]
    frozen = copy.deepcopy(original)
    result = plan(original)
    assert result['schema'] == 'rfa/paper-causal-bar-source-windows/1'
    assert result['source_bar_count'] == 2
    assert result['candidate_bar_ids'] == ['bar-0', 'bar-1']
    assert [x['status'] for x in result['bar_windows']] == ['candidate_research_only', 'candidate_research_only']
    assert original == frozen
    assert result['report_sha256'] == plan(original)['report_sha256']
    for key in ('broker_execution_allowed', 'source_vendor_attested',
                'venue_calendar_attested', 'modeled_fill_executed',
                'order_submission_authorized'):
        assert result[key] is False


@pytest.mark.parametrize('mutation', [
    {'start_at': stamp(11)},  # submitted_at == next bar start
    {'first_available_at': '2026-11-19T12:00:20+00:00'}, # receipt predates completed bar
    {'quote_at': stamp(12)}, # quote equals start
    {'quote_first_available_at': stamp(12, 1)}, # quote known after bar open
    {'quote_first_available_at': stamp(11, 56)}, # quote receipt precedes quote
    {'end_at': stamp(12)}, # zero-length bar
    {'source_id': ''}, {'symbol': 'GLD'},
])
def test_malformed_or_noncausal_first_source_bar_fails_closed(mutation):
    x = bar(0)
    with pytest.raises((ValueError, TypeError)):
        plan([replace(x, **mutation)])


def test_bar_receipt_arriving_after_next_bar_starts_is_not_retrospective_fill():
    delayed = replace(bar(0), first_available_at=stamp(14, 1))
    with pytest.raises(ValueError, match='known before next source bar'):
        plan([delayed, bar(1)])


def test_duplicate_id_or_reordered_or_overlapping_bars_are_rejected():
    with pytest.raises(ValueError, match='duplicate'):
        plan([bar(0), replace(bar(1), source_id='bar-0')])
    with pytest.raises(ValueError, match='ordered'):
        plan([bar(1), bar(0)])
    overlap = replace(bar(1), start_at='2026-11-19T12:00:30+00:00',
                      end_at='2026-11-19T12:01:15+00:00',
                      first_available_at='2026-11-19T12:01:16+00:00',
                      quote_at='2026-11-19T12:00:10+00:00',
                      quote_first_available_at='2026-11-19T12:00:20+00:00')
    with pytest.raises(ValueError, match='overlap'):
        plan([bar(0), overlap])


def test_halted_bar_is_recorded_but_not_marked_eligible():
    report = plan([bar(0, halted=True), bar(1)])
    assert report['source_bar_count'] == 2
    assert report['candidate_bar_ids'] == ['bar-1']
    assert report['bar_windows'][0]['status'] == 'halted_no_fill'


def test_cancellation_inside_bar_blocks_that_bar_and_subsequent_bars():
    report = plan(cancellation_at='2026-11-19T12:00:30+00:00')
    assert report['candidate_bar_ids'] == []
    assert [x['status'] for x in report['bar_windows']] == ['canceled_before_receipt'] * 2


def test_cancel_after_known_first_bar_allows_only_first_bar():
    report = plan(cancellation_at=stamp(13))
    assert report['candidate_bar_ids'] == ['bar-0']
    assert report['bar_windows'][1]['status'] == 'canceled_before_receipt'


def test_no_backdating_a_cancellation_to_unknown_first_bar():
    with pytest.raises(ValueError, match='cancel'):
        plan(cancellation_at=stamp(10))


def test_replay_cutoff_never_includes_future_bar_or_receipt():
    with pytest.raises(ValueError, match='future|replay'):
        plan(replay_asof=stamp(14))


def test_missing_source_quote_receipt_is_not_eligible_fill_evidence():
    with pytest.raises(ValueError):
        plan([replace(bar(0), quote_first_available_at='')])


@pytest.mark.parametrize('field,value', [
    ('bid', True), ('ask', '101'), ('volume', float('nan')),
    ('bid', 0), ('ask', 99.0), ('volume', 0), ('volatility', -0.1),
    ('halted', 0), ('source_id', 17), ('quote_at', '2026-11-19T11:58:00'),
])
def test_untrusted_bar_values_do_not_implicitly_coerce(field, value):
    with pytest.raises((TypeError, ValueError)):
        replace(bar(0), **{field: value})


def test_empty_or_excessive_source_panels_fail_closed():
    with pytest.raises(ValueError):
        plan([])
    with pytest.raises(ValueError):
        plan([bar(0)] * 253)


def test_utc_offset_equivalence_is_normalized_for_ordering():
    us = bar(0, start_at='2026-11-19T07:00:00-05:00',
             end_at='2026-11-19T07:00:45-05:00',
             first_available_at='2026-11-19T07:00:46-05:00')
    report = plan([us])
    assert report['candidate_bar_ids'] == ['bar-0']


@pytest.mark.parametrize('clock', [None, False, 9, '2026-11-19T11:00:00'])
def test_decision_clock_requires_strict_aware_instant(clock):
    with pytest.raises(ValueError, match='aware clock'):
        plan(decision_asof=clock)


@pytest.mark.parametrize('age', [0, True, False, 86401, 0.5, '120', None])
def test_source_quote_age_policy_must_be_typed_and_bounded(age):
    with pytest.raises(ValueError, match='bounded'):
        plan(max_quote_age_seconds=age)


def test_quote_too_old_for_start_even_if_market_bar_is_valid():
    old = replace(bar(0), quote_at=stamp(11, 40),
                  quote_first_available_at=stamp(11, 41))
    with pytest.raises(ValueError, match='source-age'):
        plan([old])


def test_large_int_market_values_do_not_raise_unchecked_overflow():
    for field in ('volume', 'bid', 'ask', 'volatility'):
        with pytest.raises(ValueError, match='typed finite numeric'):
            replace(bar(0), **{field: 10**1000})


def test_source_receipt_identity_hash_changes_when_quote_receipt_changes():
    a = plan([bar(0)])
    b = plan([replace(bar(0), quote_first_available_at='2026-11-19T11:59:50+00:00')])
    assert a['report_sha256'] == b['report_sha256']  # exact same receipt
    c = plan([replace(bar(0), quote_first_available_at='2026-11-19T11:59:45+00:00')])
    assert c['report_sha256'] != a['report_sha256']
    assert all(c[k] is False for k in (
        'quote_source_attested', 'original_source_first_known_attested',
        'broker_execution_allowed'))


def test_equal_cancellation_and_bar_receipt_clock_is_not_eligible():
    a = plan([bar(0)], cancellation_at='2026-11-19T12:00:46+00:00')
    assert a['candidate_bar_ids'] == []
    assert a['bar_windows'][0]['status'] == 'canceled_before_receipt'


def test_offset_aware_clocks_are_canonicalized_in_report_sha():
    a = plan([bar(0)])
    other = bar(0, start_at='2026-11-19T07:00:00-05:00',
                end_at='2026-11-19T07:00:45-05:00',
                first_available_at='2026-11-19T07:00:46-05:00',
                quote_at='2026-11-19T06:59:40-05:00',
                quote_first_available_at='2026-11-19T06:59:50-05:00')
    b = plan([other])
    assert a['report_sha256'] == b['report_sha256']


def test_three_sequential_bars_and_nontrading_gap_are_not_fills():
    third = bar(2)
    report = plan([bar(0), bar(1), third])
    assert report['source_bar_count'] == 3
    assert report['modeled_fill_executed'] is False
    assert report['broker_execution_allowed'] is False
    assert len(report['candidate_bar_ids']) == 3
    assert all('fill_price' not in x for x in report['bar_windows'])
