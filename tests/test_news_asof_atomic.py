"""Atomic #14 — reject backdated late news, immutable revisions and as-of leaks.

Fixtures are synthetic local receipts, NOT signed upstream news availability.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from data_loader.news import EventType, NewsDB, NewsEvent


def _time(day: int, hour: int = 12) -> datetime:
    return datetime(2026, 11, day, hour, tzinfo=UTC)


def _event(*, fetched: int, headline: str, sentiment: float) -> NewsEvent:
    return NewsEvent(
        published_at=_time(4),
        fetched_at=_time(fetched),
        source="fixture-publisher",
        dedup_key="synthetic-news-event",
        headline=headline,
        event_type=EventType.MACRO,
        entities=["SPY", "GLD"],
        sentiment=sentiment,
        severity=0.8,
        reliability=0.9,
    )


def test_late_nov4_story_fetched_nov7_does_not_rewrite_nov5_replay(tmp_path):
    now = [_time(7, 13)]
    db = NewsDB(tmp_path / "news.sqlite", clock=lambda: now[0])
    ev = _event(fetched=7, headline="Retrospective import", sentiment=-0.9)
    db.upsert(ev)
    assert db.query(available_asof=_time(5)) == []
    nov8 = db.query(available_asof=_time(8))
    assert len(nov8) == 1 and nov8[0].sentiment == pytest.approx(-0.9)
    # Publication time is not first availability; run after ingestion.
    old = db.query(available_asof=_time(5))
    assert old == []
    db.close()


def test_news_revision_does_not_change_prior_asof_content_or_receipt(tmp_path):
    now = [_time(4, 15)]
    db = NewsDB(tmp_path / "news.sqlite", clock=lambda: now[0])
    db.upsert(_event(fetched=4, headline="First report", sentiment=-0.2))
    snapshot = db.query_with_receipts(available_asof=_time(5))
    assert len(snapshot) == 1
    assert snapshot[0][0].headline == "First report"
    now[0] = _time(7, 16)
    db.upsert(_event(fetched=7, headline="Corrected headline", sentiment=+0.7))
    asof_frozen = db.query_with_receipts(available_asof=_time(5))
    assert len(asof_frozen) == 1
    assert asof_frozen[0][0].model_dump(mode="json") == snapshot[0][0].model_dump(
        mode="json"
    )
    assert asof_frozen[0][1] == snapshot[0][1]
    assert db.query(available_asof=_time(8))[0].sentiment == pytest.approx(0.7)
    assert db.count() == 1
    db.close()


def test_duplicate_retry_is_idempotent_at_fixed_ingestion_clock(tmp_path):
    now = [_time(4, 15)]
    db = NewsDB(tmp_path / "news.sqlite", clock=lambda: now[0])
    event = _event(fetched=4, headline="First report", sentiment=-0.2)
    first = db.upsert(event)
    second = db.upsert(event)
    assert second == first
    n = db.conn.execute("SELECT COUNT(*) FROM news_event_revisions").fetchone()[0]
    assert n == 1
    db.close()


def test_revised_current_table_and_revision_receipt_tampering_fails_closed(tmp_path):
    now = [_time(4, 15)]
    db = NewsDB(tmp_path / "news.sqlite", clock=lambda: now[0])
    db.upsert(_event(fetched=4, headline="First report", sentiment=-0.2))
    db.conn.execute(
        "UPDATE news_events SET headline='Falsified provider value' WHERE id IN "
        "(SELECT id FROM news_events)"
    )
    db.conn.commit()
    with pytest.raises(ValueError, match="current/revision consistency"):
        db.query(available_asof=_time(8))
    db.close()


def test_backdated_ingestion_clock_and_tz_naive_fetch_rejected(tmp_path):
    now = [_time(7, 15)]
    db = NewsDB(tmp_path / "news.sqlite", clock=lambda: now[0])
    db.upsert(_event(fetched=7, headline="News", sentiment=-0.2))
    now[0] = _time(5, 15)
    with pytest.raises(ValueError, match="clock moved backward"):
        db.upsert(_event(fetched=5, headline="Old", sentiment=-0.7))
    with pytest.raises(ValueError, match="explicit UTC offset"):
        NewsEvent.model_validate(
            _event(fetched=7, headline="Bad", sentiment=-0.2).model_dump()
            | {"fetched_at": datetime(2026, 11, 7, 12)}
        )
    db.close()
