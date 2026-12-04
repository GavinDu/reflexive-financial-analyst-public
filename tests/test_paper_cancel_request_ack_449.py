"""Issue #449: a request cannot be treated as an effective cancel receipt."""
from datetime import UTC, datetime, timedelta
from dataclasses import replace
import pytest

from reflexive.research.paper_bar_source_windows import (
    ModeledBarReceipt, plan_causal_bar_windows,
)


def bars():
    source = []
    for i, hour in enumerate([12, 14]):
        start = datetime(2026, 11, 19, hour, tzinfo=UTC)
        source.append(ModeledBarReceipt(
            symbol='SPY', source_id=f'bar-{i}',
            start_at=start.isoformat(),
            end_at=(start + timedelta(seconds=45)).isoformat(),
            first_available_at=(start + timedelta(seconds=46)).isoformat(),
            quote_at=(start - timedelta(seconds=20)).isoformat(),
            quote_first_available_at=(start - timedelta(seconds=10)).isoformat(),
            halted=False, bid=100., ask=100.02,
            volume=10000., volatility=.0,
        ))
    return source


def plan(*, cancellation_at=None, cancellation_requested_at=None):
    return plan_causal_bar_windows(
        bars(), symbol='SPY',
        submitted_at='2026-11-19T11:00:00Z',
        decision_asof='2026-11-19T10:00:00Z',
        replay_asof='2026-11-19T17:00:00Z',
        cancellation_at=cancellation_at,
        cancellation_requested_at=cancellation_requested_at,
    )


def test_cancel_request_does_not_censor_fill_before_modeled_cancel_effectiveness():
    r = plan(cancellation_requested_at='2026-11-19T12:00:30Z',
             cancellation_at='2026-11-19T13:00:00Z')
    assert r['candidate_bar_ids'] == ['bar-0']
    assert [x['status'] for x in r['bar_windows']] == [
        'candidate_research_only', 'canceled_before_receipt']
    assert r['cancellation_requested_at'] == '2026-11-19T12:00:30+00:00'
    assert r['cancellation_at'] == '2026-11-19T13:00:00+00:00'
    assert r['modeled_cancel_ack_source_attested'] is False
    assert r['broker_execution_allowed'] is False


def test_first_bar_already_unavailable_before_ack_can_be_modeled_candidate():
    r = plan(cancellation_requested_at='2026-11-19T12:00:00Z',
             cancellation_at='2026-11-19T12:00:50Z')
    assert r['candidate_bar_ids'] == ['bar-0']


def test_cancel_ack_at_same_receipt_time_blocks_first_source():
    r = plan(cancellation_requested_at='2026-11-19T12:00:30Z',
             cancellation_at='2026-11-19T12:00:46Z')
    assert r['candidate_bar_ids'] == []


def test_request_without_effective_cancel_ack_fails_closed():
    with pytest.raises(ValueError, match='cancel.*ack|ack.*cancel|effective'):
        plan(cancellation_requested_at='2026-11-19T12:00:30Z')


@pytest.mark.parametrize('requested,ack', [
    ('2026-11-19T13:00:00Z', '2026-11-19T12:00:30Z'),
    ('2026-11-19T11:00:00Z', '2026-11-19T12:00:30Z'),
    ('2026-11-19T18:00:00Z', '2026-11-19T18:00:00Z'),
    ('2026-11-19T12:00:30', '2026-11-19T13:00:00Z'),
    (False, '2026-11-19T13:00:00Z'),
])
def test_forged_cancel_requested_or_ack_order_fails(requested, ack):
    with pytest.raises(ValueError):
        plan(cancellation_requested_at=requested, cancellation_at=ack)


def test_same_effective_cancel_with_distinct_request_clocks_has_distinct_digest():
    a = plan(cancellation_requested_at='2026-11-19T11:30:00Z',
             cancellation_at='2026-11-19T13:00:00Z')
    b = plan(cancellation_requested_at='2026-11-19T12:00:30Z',
             cancellation_at='2026-11-19T13:00:00Z')
    assert a['bar_windows'] == b['bar_windows']
    assert a['report_sha256'] != b['report_sha256']


def test_existing_one_effective_cancel_clock_remains_conservative():
    a = plan(cancellation_at='2026-11-19T12:00:30Z')
    assert a['candidate_bar_ids'] == []
    assert a['cancellation_requested_at'] is None
    assert a['modeled_cancel_ack_source_attested'] is False
