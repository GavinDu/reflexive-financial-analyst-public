from __future__ import annotations

from datetime import UTC, datetime
from hashlib import sha256

import pytest

from data_loader.news import (
    EventType,
    NewsDB,
    NewsEvent,
    top_news_events,
)


def _event(**overrides):
    values = {
        "published_at": datetime(2026, 1, 2, 7, tzinfo=UTC),
        "source": "ResearchWire",
        "source_version": "researchwire-api-v2",
        "source_revision_id": "revision-local",
        "headline": "Monthly activity report",
        "event_type": EventType.MACRO,
        "sentiment": 0.1,
        "severity": 0.4,
        "reliability": 0.8,
        "fetched_at": datetime(2026, 1, 2, 8, tzinfo=UTC),
        "dedup_key": "researchwire|2026-01-02|monthly-activity",
    }
    values.update(overrides)
    return NewsEvent(**values)


def test_news_revision_preserves_license_and_source_availability_metadata(tmp_path):
    db = NewsDB(tmp_path / "news.sqlite3")
    event = _event(
        source_version="researchwire-api-v2",
        source_revision_id="revision-7",
        vendor_first_available_at=datetime(2026, 1, 2, 7, 30, tzinfo=UTC),
        vendor_first_available_attested=True,
        availability_evidence_sha256=sha256(b"vendor availability").hexdigest(),
        license_id="CC-BY-4.0",
        license_terms_sha256=sha256(b"CC-BY terms").hexdigest(),
        redistribution_allowed=True,
        attribution_required=True,
    )
    db.upsert(event)

    current = db.query()
    assert len(current) == 1
    assert current[0].source_revision_id == "revision-7"
    assert current[0].vendor_first_available_attested is True
    assert current[0].license_id == "CC-BY-4.0"
    assert current[0].redistribution_allowed is True

    with pytest.raises(PermissionError, match="requires attribution"):
        db.query_for_distribution()
    distributed = db.query_for_distribution(attribution_provided=True)
    assert distributed[0].license_terms_sha256 == event.license_terms_sha256
    db.close()


def test_news_redistribution_fails_closed_for_unknown_license(tmp_path):
    db = NewsDB(tmp_path / "news.sqlite3")
    db.upsert(_event())
    with pytest.raises(PermissionError, match="does not authorize redistribution"):
        db.query_for_distribution()
    db.close()


def test_news_vendor_first_available_attestation_requires_complete_evidence():
    with pytest.raises(ValueError, match="requires timestamp"):
        _event(
            source_version="researchwire-api-v2",
            source_revision_id="revision-7",
            vendor_first_available_at=datetime(2026, 1, 2, 7, 30, tzinfo=UTC),
            vendor_first_available_attested=True,
            availability_evidence_sha256=None,
        )


def test_news_first_available_cannot_precede_publication_or_fetch():
    with pytest.raises(ValueError, match="precedes news publication"):
        _event(
            vendor_first_available_at=datetime(2026, 1, 2, 6, 30, tzinfo=UTC),
        )
    with pytest.raises(ValueError, match="fetched before vendor first availability"):
        _event(
            vendor_first_available_at=datetime(2026, 1, 2, 8, 30, tzinfo=UTC),
            vendor_first_available_attested=True,
            source_version="researchwire-api-v2",
            source_revision_id="revision-7",
            availability_evidence_sha256=sha256(b"availability").hexdigest(),
        )


def test_news_redistribution_requires_license_terms_digest():
    with pytest.raises(ValueError, match="pinned license terms"):
        _event(license_id="CC-BY-4.0", redistribution_allowed=True)


def test_news_query_exposes_source_use_receipts_with_local_or_vendor_basis(tmp_path):
    db = NewsDB(tmp_path / "news.sqlite3")
    local = _event(dedup_key="researchwire|local")
    attested = _event(
        dedup_key="researchwire|attested",
        source_version="researchwire-api-v2",
        source_revision_id="revision-7",
        vendor_first_available_at=datetime(2026, 1, 2, 7, 30, tzinfo=UTC),
        vendor_first_available_attested=True,
        availability_evidence_sha256=sha256(b"vendor availability").hexdigest(),
    )
    db.upsert_many([local, attested])
    receipts = db.query_source_use_receipts(available_asof=datetime.now(UTC))
    by_key = {receipt.vintage.observation_id: receipt for receipt in receipts}
    assert by_key[local.dedup_key].availability_basis == "local_first_observed"
    assert by_key[attested.dedup_key].availability_basis == "vendor_attested"
    db.close()


def test_news_local_first_observed_uses_database_ingestion_not_fetched_at(tmp_path):
    ingestion_time = datetime(2026, 1, 2, 9, tzinfo=UTC)
    db = NewsDB(tmp_path / "news-local-ingestion.sqlite3", clock=lambda: ingestion_time)
    event = _event(
        fetched_at=datetime(2026, 1, 2, 8, tzinfo=UTC),
        dedup_key="researchwire|local-ingestion-boundary",
    )
    db.upsert(event)

    before_ingestion = db.query_source_use_receipts(
        available_asof=datetime(2026, 1, 2, 8, 30, tzinfo=UTC)
    )
    at_ingestion = db.query_source_use_receipts(
        available_asof=datetime(2026, 1, 2, 9, 30, tzinfo=UTC)
    )

    assert before_ingestion == []
    assert len(at_ingestion) == 1
    assert at_ingestion[0].availability_basis == "local_first_observed"
    assert at_ingestion[0].vintage.first_available_at is None
    assert at_ingestion[0].vintage.ingested_at == ingestion_time
    db.close()


def test_top_news_events_enforces_distribution_rights_and_preserves_metadata(tmp_path):
    db = NewsDB(tmp_path / "news-distribution.sqlite3")
    db.upsert(
        _event(
            url="https://researchwire.example/story/1",
            source_version="researchwire-api-v2",
            source_revision_id="revision-7",
            license_id="CC-BY-4.0",
            license_terms_sha256=sha256(b"CC-BY terms").hexdigest(),
            redistribution_allowed=True,
            attribution_required=True,
        )
    )
    db.close()

    events = top_news_events(
        tmp_path / "news-distribution.sqlite3", since_days=3650
    )
    assert len(events) == 1
    event = events[0]
    assert event["source"] == "ResearchWire"
    assert event["url"] == "https://researchwire.example/story/1"
    assert event["source_version"] == "researchwire-api-v2"
    assert event["source_revision_id"] == "revision-7"
    assert event["license_id"] == "CC-BY-4.0"
    assert event["license_terms_sha256"] == sha256(b"CC-BY terms").hexdigest()
    assert event["redistribution_allowed"] is True
    assert event["attribution_required"] is True


def test_top_news_events_omits_unlicensed_content_by_failing_closed(tmp_path):
    db = NewsDB(tmp_path / "news-unlicensed.sqlite3")
    db.upsert(_event())
    db.close()

    with pytest.raises(PermissionError, match="does not authorize redistribution"):
        top_news_events(tmp_path / "news-unlicensed.sqlite3", since_days=3650)
