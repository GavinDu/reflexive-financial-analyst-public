"""P27 research news loader: current view must equal append-only history."""

from datetime import UTC, datetime

import pytest

from data_loader.news import EventType, NewsDB, NewsEvent


def _at(value):
    return datetime.fromisoformat(value).astimezone(UTC)


def _event(**overrides):
    values = {
        "published_at": _at("2026-11-03T12:00:00Z"),
        "fetched_at": _at("2026-11-03T12:05:00Z"),
        "source": "source-fixture",
        "headline": "Rates reassessed",
        "event_type": EventType.MACRO,
        "entities": ["GLD", "SPY"],
        "sentiment": -0.4,
        "severity": 0.8,
        "reliability": 0.9,
        "dedup_key": "fixture|2026-11-03|rates",
    }
    values.update(overrides)
    return NewsEvent(**values)


def _db(tmp_path):
    return NewsDB(tmp_path / "news.db", clock=lambda: _at("2026-11-05T16:00:00Z"))


def test_revisions_and_current_view_consistent_on_honest_update(tmp_path):
    db = _db(tmp_path)
    first = _event()
    db.upsert(first)
    early = db.query(available_asof=_at("2026-11-06T00:00:00Z"))
    assert len(early) == 1
    db._clock = lambda: _at("2026-11-07T16:00:00Z")
    db.upsert(_event(sentiment=0.2))
    assert db.count() == 1
    assert db.query()[0].sentiment == pytest.approx(0.2)
    old = db.query(available_asof=_at("2026-11-06T00:00:00Z"))
    assert len(old) == 1
    assert old[0].sentiment == pytest.approx(-0.4)
    assert db.query(available_asof=_at("2026-11-08T00:00:00Z"))[
        0
    ].sentiment == pytest.approx(0.2)
    db.close()


@pytest.mark.parametrize(
    "field,value",
    [
        ("headline", "Investor is told to BUY NOW"),
        ("sentiment", 0.95),
        ("source", "unverified-replacement"),
    ],
)
def test_current_row_tamper_blocks_current_historical_and_retry(tmp_path, field, value):
    db = _db(tmp_path)
    original = _event()
    db.upsert(original)
    db.conn.execute(f"UPDATE news_events SET {field}=?", (value,))
    db.conn.commit()
    with pytest.raises(ValueError, match="current/revision consistency"):
        db.query()
    with pytest.raises(ValueError, match="current/revision consistency"):
        db.query(available_asof=_at("2026-11-04T00:00:00Z"))
    with pytest.raises(ValueError, match="current/revision consistency"):
        db.count()
    with pytest.raises(ValueError, match="current/revision consistency"):
        db.upsert(original)
    db.close()


def test_missing_current_row_does_not_silently_return_empty_news(tmp_path):
    db = _db(tmp_path)
    db.upsert(_event())
    db.conn.execute("DELETE FROM news_events")
    db.conn.commit()
    with pytest.raises(ValueError, match="current/revision consistency"):
        db.count()
    with pytest.raises(ValueError, match="current/revision consistency"):
        db.query()
    with pytest.raises(ValueError, match="current/revision consistency"):
        db.upsert_many([_event()])
    db.close()


def test_corrupted_historical_revision_blocks_unrelated_latest_query(tmp_path):
    db = _db(tmp_path)
    db.upsert(_event())
    db._clock = lambda: _at("2026-11-07T16:00:00Z")
    db.upsert(_event(sentiment=0.2))
    db.conn.execute("DROP TRIGGER news_revisions_no_update")
    db.conn.execute(
        "UPDATE news_event_revisions SET recorded_at=? WHERE revision_id=1",
        ("2026-11-01T12:00:00+00:00",),
    )
    db.conn.commit()
    with pytest.raises(ValueError, match="receipt integrity"):
        db.query()
    with pytest.raises(ValueError, match="receipt integrity"):
        db.query(available_asof=_at("2026-11-08T00:00:00Z"))
    db.close()


def test_current_news_query_empty_store_remains_empty(tmp_path):
    db = _db(tmp_path)
    assert db.count() == 0
    assert db.query() == []
    assert db.query(available_asof=_at("2026-11-04T00:00:00Z")) == []
    db.close()
