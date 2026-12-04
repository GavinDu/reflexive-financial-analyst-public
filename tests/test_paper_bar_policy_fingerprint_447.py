"""Issue #447: a source-window fingerprint must bind its validation policy."""
from datetime import UTC, datetime, timedelta
from dataclasses import replace
import pytest

from reflexive.research.paper_bar_source_windows import (
    ModeledBarReceipt, plan_causal_bar_windows,
)


def source_bar(seconds=45):
    start = datetime(2026,11,19,12,tzinfo=UTC)
    return ModeledBarReceipt(
        symbol='SPY', source_id='SPY-20261119-1',
        start_at=start.isoformat(),
        end_at=(start+timedelta(seconds=seconds)).isoformat(),
        first_available_at=(start+timedelta(seconds=seconds+1)).isoformat(),
        quote_at=(start-timedelta(seconds=20)).isoformat(),
        quote_first_available_at=(start-timedelta(seconds=10)).isoformat(),
        halted=False, bid=100.0, ask=100.02,
        volume=10000.0, volatility=.01,
    )


def replay(*, max_age=120, bars=None):
    return plan_causal_bar_windows(
        bars if bars is not None else [source_bar()],
        symbol='SPY', submitted_at='2026-11-19T11:00:00Z',
        decision_asof='2026-11-19T10:00:00Z',
        replay_asof='2026-11-19T15:00:00Z',
        max_quote_age_seconds=max_age)


def test_policy_change_must_change_source_report_digest_even_when_bars_same():
    a = replay(max_age=90)
    b = replay(max_age=120)
    assert a['candidate_bar_ids'] == b['candidate_bar_ids']
    assert a['bar_windows'] == b['bar_windows']
    assert a['max_quote_age_seconds'] == 90
    assert b['max_quote_age_seconds'] == 120
    assert a['report_sha256'] != b['report_sha256']


@pytest.mark.parametrize('a,b', [(66,120), (70,121), (120,86400)])
def test_valid_alternative_quote_age_policy_not_replayed_under_prior_fingerprint(a,b):
    first, second = replay(max_age=a), replay(max_age=b)
    assert first['candidate_bar_ids'] == second['candidate_bar_ids']
    assert first['report_sha256'] != second['report_sha256']


def test_repeated_identical_policy_source_and_clocks_hash_deterministically():
    first, second = replay(max_age=120), replay(max_age=120)
    assert first == second
    assert first['broker_execution_allowed'] is False
    assert first['order_submission_authorized'] is False


def test_stronger_quote_freshness_policy_still_rejects_source_at_bar_end():
    # At end, prebar quote is 65s old. At start, it is just 20s old.
    with pytest.raises(ValueError, match='source-age'):
        replay(max_age=60)


def test_claimed_source_policy_never_grants_broker_promotion():
    report = replay(max_age=66)
    for name in ('source_vendor_attested', 'venue_calendar_attested',
                 'quote_source_attested', 'broker_execution_allowed',
                 'order_submission_authorized', 'modeled_fill_executed'):
        assert report[name] is False
