"""Historical news response must start at a completed source EOD bar after known receipt."""
from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from data_loader import EventType
from reflexive.research.hidden.events import events_from_newsdb

UTC = timezone.utc


def ts(day, hour=12):
    return datetime(2026, 11, day, hour, tzinfo=UTC)


def source(*, naive=False):
    idx = pd.bdate_range('2026-11-02', periods=10, tz='UTC') + pd.Timedelta(hours=21)
    return pd.DataFrame({'GLD': [100.] * len(idx)},
                        index=idx.tz_localize(None) if naive else idx)


def event(*, published=4, fetched=7, headline='late news'):
    return SimpleNamespace(published_at=ts(published), fetched_at=ts(fetched),
                           headline=headline, event_type=EventType.MACRO,
                           reliability=.8)


class LocalReceiptStore:
    def __init__(self, rows):
        self.rows, self.receipt_calls = rows, []

    def query_with_receipts(self, *, available_asof, min_severity, limit):
        self.receipt_calls.append(available_asof)
        return [(e, recorded) for e, recorded in self.rows
                if max(e.published_at, e.fetched_at, recorded) <= available_asof][:limit]

    def query(self, **kwargs):
        raise AssertionError('receipt-less historical news query must not run')


def test_late_nov4_story_known_nov7_not_mapped_back_to_nov5():
    db = LocalReceiptStore([(event(), ts(7, 14))])
    out = events_from_newsdb(db, source(), available_asof=ts(9, 23))
    assert [e['date'] for e in out] == [source().index[5]]
    assert out[0]['source'] == 'newsdb' and out[0]['confidence'] == .8
    assert db.receipt_calls == [ts(9, 23)]


def test_no_completed_bar_after_nov7_asof_nov8():
    db = LocalReceiptStore([(event(), ts(7, 14))])
    assert events_from_newsdb(db, source(), available_asof=ts(8, 23)) == []


def test_revision_recorded_sunday_not_mapped_to_first_publication_bar():
    db = LocalReceiptStore([(event(fetched=4), ts(8, 14))])
    assert [r['date'] for r in events_from_newsdb(db, source(), available_asof=ts(9, 23))] == [source().index[5]]
    assert events_from_newsdb(db, source(), available_asof=ts(6, 23)) == []


def test_friday_after_close_known_event_waits_for_next_source_bar():
    db = LocalReceiptStore([(event(published=6, fetched=6), ts(6, 22))])
    assert [r['date'] for r in events_from_newsdb(db, source(), available_asof=ts(9, 23))] == [source().index[5]]


def test_exact_close_receipt_without_source_event_sequence_waits_for_next_bar():
    db = LocalReceiptStore([(event(published=6, fetched=6), ts(6, 21))])
    assert [r['date'] for r in events_from_newsdb(db, source(), available_asof=ts(9, 23))] == [source().index[5]]


def test_morning_news_is_first_actionable_at_same_day_completed_close():
    db = LocalReceiptStore([(event(published=4, fetched=4), ts(4, 14))])
    assert [r['date'] for r in events_from_newsdb(db, source(), available_asof=ts(4, 23))] == [source().index[2]]


def test_naive_source_dates_are_not_independent_venue_close_receipts():
    with pytest.raises(ValueError, match='aware source sessions'):
        events_from_newsdb(LocalReceiptStore([]), source(naive=True), available_asof=ts(9, 23))


def test_without_news_revision_receipts_no_fallback_to_pubdate_query():
    with pytest.raises(ValueError, match='revision receipts'):
        events_from_newsdb(object(), source(), available_asof=ts(9, 23))


@pytest.mark.parametrize('recorded', [ts(10, 14), datetime(2026, 11, 7, 14), None])
def test_adversarial_unverified_revision_timestamp_fails_closed(recorded):
    class LyingStore(LocalReceiptStore):
        def query_with_receipts(self, **kwargs):
            return [(event(), recorded)]
    with pytest.raises(ValueError, match='receipt|cutoff|observed'):
        events_from_newsdb(LyingStore([]), source(), available_asof=ts(9, 23))


def test_receipt_cannot_predate_fetch_time():
    class LyingStore(LocalReceiptStore):
        def query_with_receipts(self, **kwargs):
            return [(event(fetched=7), ts(6, 23))]
    with pytest.raises(ValueError, match='not observed|cutoff'):
        events_from_newsdb(LyingStore([]), source(), available_asof=ts(9, 23))


def test_two_marks_same_utc_day_cannot_count_as_distinct_source_sessions():
    frame = source()
    duplicate = frame.iloc[[1]].copy()
    duplicate.index = duplicate.index + pd.Timedelta(minutes=1)
    frame = pd.concat([frame.iloc[:2], duplicate, frame.iloc[2:]])
    with pytest.raises(ValueError, match='one observed source session per UTC day'):
        events_from_newsdb(LocalReceiptStore([]), frame, available_asof=ts(9, 23))


def test_no_source_price_bar_after_story_means_no_event_lookahead():
    db = LocalReceiptStore([(event(published=17, fetched=17), ts(17, 18))])
    assert events_from_newsdb(db, source(), available_asof=ts(17, 23)) == []
