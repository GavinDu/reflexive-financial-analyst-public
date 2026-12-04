"""#175: a Nov 7 imported story cannot contaminate a Nov 5 hidden fold."""
from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest

from data_loader.news import EventType, NewsDB, NewsEvent
from reflexive.research.hidden.events import events_from_newsdb


def _at(day, hour=12):
    return datetime(2026, 11, day, hour, tzinfo=UTC)


def _event(*, fetched=7, headline="First"):
    return NewsEvent(
        published_at=_at(4), fetched_at=_at(fetched),
        source="fixture-news-not-independent-publisher",
        dedup_key="rfa/175/nov4", headline=headline,
        event_type=EventType.MACRO, entities=["GLD"],
        sentiment=-.6, severity=.8, reliability=.9,
    )


def _close(*, aware=True):
    dates = pd.bdate_range("2026-11-03", periods=8, tz="UTC")
    dates = dates + pd.Timedelta(hours=20) if aware else dates.tz_localize(None)
    return pd.DataFrame({"GLD": [100.0] * len(dates)}, index=dates)


def test_late_import_after_decision_is_excluded_from_historical_fold(tmp_path):
    now = [_at(7, 14)]
    db = NewsDB(tmp_path / "news.db", clock=lambda: now[0])
    try:
        db.upsert(_event(fetched=7, headline="Retrospective import"))
        assert events_from_newsdb(
            db, _close(), available_asof=_at(5, 23)) == []
        # Nov 7 (Saturday) first receipt has no completed EOD price bar by
        # the Sunday Nov 8 decision. Do not re-date it to Thursday Nov 5.
        assert events_from_newsdb(
            db, _close(), available_asof=_at(8, 23)) == []
        later = events_from_newsdb(
            db, _close(), available_asof=_at(9, 23))
        assert len(later) == 1
        assert later[0]["label"] == "Retrospective import"
        assert later[0]["date"] == _close().index[4]
    finally:
        db.close()


def test_later_revised_news_cannot_rewrite_prior_fold(tmp_path):
    now = [_at(4, 15)]
    db = NewsDB(tmp_path / "news.db", clock=lambda: now[0])
    try:
        db.upsert(_event(fetched=4, headline="First known"))
        first = events_from_newsdb(
            db, _close(), available_asof=_at(5, 23))
        assert [e["label"] for e in first] == ["First known"]
        now[0] = _at(7, 15)
        db.upsert(_event(fetched=7, headline="Later correction"))
        assert events_from_newsdb(
            db, _close(), available_asof=_at(5, 23)) == first
        assert events_from_newsdb(
            db, _close(), available_asof=_at(8, 23)) == []
        later = events_from_newsdb(
            db, _close(), available_asof=_at(9, 23))
        assert [e["label"] for e in later] == ["Later correction"]
        assert first[0]["date"] == _close().index[1]
        assert later[0]["date"] == _close().index[4]
    finally:
        db.close()


def test_unwitnessed_naive_source_calendar_cannot_claim_completed_news_response(tmp_path):
    now = [_at(7, 14)]
    db = NewsDB(tmp_path / "news.db", clock=lambda: now[0])
    try:
        db.upsert(_event())
        a = events_from_newsdb(db, _close(), available_asof=_at(9, 23))
        assert [e["date"] for e in a] == [_close().index[4]]
        with pytest.raises(ValueError, match="aware source sessions"):
            events_from_newsdb(db, _close(aware=False),
                               available_asof=_at(9, 23))
    finally:
        db.close()


@pytest.mark.parametrize("invalid", [
    None, "2026-11-05T23:00:00Z", datetime(2026, 11, 5, 23),
])
def test_cutoff_must_be_explicit_aware_instant(invalid):
    class NeverQueried:
        def query(self, **kwargs):
            raise AssertionError("unvalidated cutoff reached news store")
    with pytest.raises(ValueError, match="explicit aware as-of cutoff"):
        events_from_newsdb(NeverQueried(), _close(), available_asof=invalid)


def test_adversarial_current_view_adapter_cannot_backdate_future_fetched_news():
    class LyingStore:
        def query_with_receipts(self, **kwargs):
            assert "available_asof" in kwargs
            return [(_event(fetched=7), _at(7, 14))]
    with pytest.raises(ValueError, match="not observed by historical as-of cutoff"):
        events_from_newsdb(LyingStore(), _close(), available_asof=_at(5, 23))


def test_actual_anchored_walkforward_forwards_each_observed_fold_cutoff(
        monkeypatch):
    """The real fold runner must never fall back to a no-asof news query."""
    import numpy as np

    from reflexive.research.hidden import events
    from reflexive.research.hidden.walkforward import walk_forward_event_score

    index = pd.bdate_range("2024-01-02", periods=430, tz="UTC")
    rng = np.random.default_rng(175)
    returns = rng.normal(0, .01, size=(len(index), 3))
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(returns, axis=0)),
        index=index, columns=["GLD", "SPY", "TLT"],
    )
    cutoffs = []

    def inspect_historical_query(db, panel, *, available_asof):
        stamp = pd.Timestamp(available_asof)
        assert stamp.tzinfo is not None
        assert stamp == panel.index[-1]
        cutoffs.append(stamp)
        return []

    monkeypatch.setattr(events, "events_from_newsdb", inspect_historical_query)
    result = walk_forward_event_score(
        close, "GLD", horizon=5, step=63, n_factors=2,
        min_events=3, min_assets=2, news_db=object(),
    )
    assert isinstance(result, pd.DataFrame)
    assert len(cutoffs) >= 1
    assert cutoffs == sorted(set(cutoffs))
    assert max(cutoffs) < index[-1]
