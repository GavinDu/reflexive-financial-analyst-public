# Epic #72 port: test cases kept from branch feat/epic2-causal-multibar-source-443.
# They were missing from main and pass against main unchanged.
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






