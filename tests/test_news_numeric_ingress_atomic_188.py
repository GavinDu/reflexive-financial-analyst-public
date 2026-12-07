"""#188: data-only news factor metrics reject coerced booleans/text at DB edge."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from data_loader.news import (
    EventType,
    NewsDB,
    NewsEvent,
    validate_news_events,
)


def _raw(key="wire|strict-188", **updates):
    return {
        "published_at": "2026-11-04T10:00:00Z",
        "fetched_at": "2026-11-07T14:00:00Z",
        "source": "unverified-wire",
        "headline": "Gold price changes after policy release",
        "event_type": EventType.MACRO,
        "sentiment": -0.7,
        "severity": 0.8,
        "reliability": 0.4,
        "dedup_key": key,
        "entities": ["GLD"],
    } | updates


@pytest.mark.parametrize(
    "field,bad",
    [
        ("sentiment", True),
        ("sentiment", False),
        ("sentiment", "-0.7"),
        ("sentiment", float("nan")),
        ("severity", True),
        ("severity", "0.8"),
        ("severity", float("inf")),
        ("severity", float("-inf")),
        ("reliability", True),
        ("reliability", "0.4"),
        ("reliability", None),
        ("reliability", []),
    ],
)
def test_direct_news_evidence_cannot_coerce_sources(field, bad):
    with pytest.raises(ValueError, match="strictly typed numeric|finite"):
        NewsEvent(**_raw(**{field: bad}))


def test_agent_validation_rejects_numeric_like_text_without_writing():
    good = NewsEvent(**_raw())
    report = validate_news_events(
        [
            good.model_dump(mode="python"),
            _raw(key="fake|1", sentiment=True),
            _raw(key="fake|2", severity="0.8"),
        ]
    )
    assert len(report.valid) == 1
    assert len(report.invalid) == 2
    assert all(entry["errors"] for entry in report.invalid)


def test_ledger_rejects_copy_update_bool_before_json_destroys_native_type(tmp_path):
    now = datetime(2026, 11, 8, 14, tzinfo=UTC)
    db = NewsDB(tmp_path / "news.sqlite3", clock=lambda: now)
    try:
        valid = NewsEvent(**_raw())
        for field, bad in (
            ("sentiment", True),
            ("sentiment", "-0.8"),
            ("severity", True),
            ("severity", "0.8"),
            ("reliability", True),
            ("reliability", float("nan")),
        ):
            forged = valid.model_copy(update={field: bad})
            with pytest.raises(ValueError, match="strictly typed numeric|finite"):
                db.upsert(forged)
        assert db.count() == 0
        assert db.upsert(valid)
        observed = db.query(available_asof=datetime(2026, 11, 8, 15, tzinfo=UTC))
        assert len(observed) == 1
        assert observed[0].severity == 0.8
        assert observed[0].reliability == 0.4
    finally:
        db.close()


def test_atomic_batch_rolls_back_prior_valid_item_after_forged_second(tmp_path):
    now = datetime(2026, 11, 8, 14, tzinfo=UTC)
    db = NewsDB(tmp_path / "batch.sqlite3", clock=lambda: now)
    try:
        valid = NewsEvent(**_raw(key="legitimate|batch"))
        tampered = NewsEvent(**_raw(key="forged|batch")).model_copy(
            update={"severity": True}
        )
        with pytest.raises(ValueError, match="strictly typed numeric"):
            db.upsert_many([valid, tampered])
        assert db.count() == 0
        assert db.query(available_asof=datetime(2026, 11, 8, 15, tzinfo=UTC)) == []
    finally:
        db.close()
