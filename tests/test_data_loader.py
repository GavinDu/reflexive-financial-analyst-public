"""Tests for the decoupled news DB: schema, dedup, queries, core wiring."""

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
from pydantic import ValidationError

from data_loader import EventType, NewsDB, NewsEvent, daily_sentiment, top_news_events
from reflexive.core.factors import factor_news_sentiment
from reflexive.core.state import (
    attach_news_sentiment,
    build_state_from_frames,
    make_synthetic_bars,
)
from reflexive.platform.daily import render_briefing


def _ev(**kw):
    base = {
        "published_at": datetime.now(UTC) - timedelta(hours=2),
        "source": "Reuters",
        "headline": "Brent spikes on Hormuz disruption",
        "summary": "Two tankers struck; Brent +5%.",
        "entities": ["BZ=F", "SPY"],
        "event_type": EventType.ENERGY,
        "sentiment": -0.6,
        "severity": 0.8,
        "reliability": 0.9,
        "dedup_key": "reuters|2026-10-18|brent-spikes-hormuz",
    }
    base.update(kw)
    return NewsEvent(**base)


def test_schema_rejects_bad_scores():
    with pytest.raises(ValidationError):
        _ev(sentiment=2.0)
    with pytest.raises(ValidationError):
        _ev(severity=-0.1)
    with pytest.raises(ValidationError):
        _ev(reliability=1.5)


def test_upsert_dedups_on_dedup_key(tmp_path):
    db = NewsDB(tmp_path / "n.sqlite3")
    db.upsert(_ev())
    db.upsert(_ev(severity=0.9))  # same story, updated severity
    assert db.count() == 1
    got = db.query()[0]
    assert got.severity == 0.9
    db.close()


def test_query_filters(tmp_path):
    db = NewsDB(tmp_path / "n.sqlite3")
    db.upsert(_ev())
    db.upsert(
        _ev(
            headline="Fed holds rates",
            event_type=EventType.MACRO,
            entities=["SPY"],
            sentiment=0.1,
            severity=0.3,
            dedup_key="reuters|2026-10-18|fed-holds",
        )
    )
    db.upsert(
        _ev(
            headline="Old story",
            severity=0.9,
            published_at=datetime.now(UTC) - timedelta(days=30),
            dedup_key="reuters|2026-09-18|old-story",
        )
    )
    assert len(db.query(entities=["BZ=F"])) == 2  # both energy rows
    assert len(db.query(event_types=[EventType.MACRO])) == 1
    assert len(db.query(min_severity=0.7)) == 2
    assert len(db.query(since=datetime.now(UTC) - timedelta(days=7))) == 2
    db.close()


def test_daily_sentiment_severity_weighted(tmp_path):
    db = NewsDB(tmp_path / "n.sqlite3")
    day = datetime.now(UTC)
    db.upsert(_ev(sentiment=-1.0, severity=1.0, published_at=day, dedup_key="a|1"))
    db.upsert(
        _ev(
            sentiment=+1.0,
            severity=0.25,
            published_at=day,
            headline="Minor bullish note",
            dedup_key="a|2",
        )
    )
    s = daily_sentiment(db)
    # (-1*1 + 1*0.25) / 1.25 = -0.6
    assert abs(s.iloc[-1] - (-0.6)) < 1e-9
    db.close()
    empty_db = NewsDB(tmp_path / "empty.sqlite3")
    try:
        assert daily_sentiment(empty_db).empty
    finally:
        empty_db.close()


def test_factor_news_sentiment_empty_db(tmp_path):
    idx = pd.bdate_range("2026-01-01", periods=10)
    db = NewsDB(tmp_path / "e.sqlite3")
    try:
        out = factor_news_sentiment(db, idx)
    finally:
        db.close()
    assert out.empty


def test_attach_news_sentiment_missing_db_unchanged():
    syn = make_synthetic_bars(["SPY"])
    st = build_state_from_frames(syn["close"], syn["volume"], syn["ohlc"], syn["macro"])
    before = set(st.factors)
    out = attach_news_sentiment(st, db_path="/nonexistent/news.sqlite3")
    assert set(out.factors) == before
    assert "news" not in out.factors


def test_attach_news_sentiment_seeded(tmp_path):
    db = NewsDB(tmp_path / "n.sqlite3")
    for i in range(5):
        db.upsert(
            _ev(
                headline=f"Story {i}",
                published_at=datetime.now(UTC) - timedelta(days=i),
                dedup_key=f"reuters|2026-10-1{i}|story-{i}",
            )
        )
    db.close()
    syn = make_synthetic_bars(["SPY"])
    st = build_state_from_frames(syn["close"], syn["volume"], syn["ohlc"], syn["macro"])
    out = attach_news_sentiment(st, db_path=tmp_path / "n.sqlite3")
    assert "news" in out.factors
    assert "news_sentiment" in out.factors["news"].columns
    assert "news_sentiment" in out.factors["expectations"].columns


def test_top_news_events_missing_db():
    assert top_news_events("/nonexistent/news.sqlite3") == []


def _briefing_result(news_events):
    return {
        "date": "2026-10-18",
        "asof": "2026-10-17",
        "errors": [],
        "holdings_summary": {
            "total_market_value": 360000,
            "n_positions": 2,
            "total_unrealized": 0,
            "total_unrealized_pct": 0.0,
            "largest_position": "IAU",
            "largest_weight": 0.44,
        },
        "positions": [],
        "regime": "expansion",
        "repricing_probability": 0.45,
        "top_mispricings": [],
        "portfolio_risk": {},
        "net_worth": None,
        "energy_shock_watch": False,
        "recent_shocks": [],
        "news_events": news_events,
        "live_features": [],
    }


def test_briefing_news_section_fallback():
    md = render_briefing(_briefing_result([]))
    assert "no agent-fed events in the news DB yet" in md


def test_briefing_news_section_lists_events():
    md = render_briefing(
        _briefing_result(
            [
                {
                    "published_at": "2026-10-18",
                    "source": "Reuters",
                    "headline": "Brent spikes on Hormuz disruption",
                    "event_type": "energy",
                    "sentiment": -0.6,
                    "severity": 0.8,
                    "entities": ["BZ=F"],
                }
            ]
        )
    )
    assert "Brent spikes on Hormuz disruption" in md
    assert "▼" in md  # negative sentiment arrow


# ---------------------------------------------------------------------------
# Contract validator
# ---------------------------------------------------------------------------

from data_loader import validate_news_events


def _raw(**kw):
    from datetime import datetime

    base = {
        "published_at": datetime.now(UTC).isoformat(),
        "source": "Reuters",
        "headline": "Brent spikes on Hormuz disruption",
        "entities": ["BZ=F"],
        "event_type": "energy",
        "sentiment": -0.6,
        "severity": 0.8,
        "reliability": 0.9,
        "dedup_key": "reuters|2026-10-18|brent-spikes",
    }
    base.update(kw)
    return base


def test_validator_accepts_clean_batch():
    rep = validate_news_events(
        [_raw(), _raw(headline="Fed holds", dedup_key="reuters|2026-10-18|fed")]
    )
    assert rep.ok
    assert len(rep.valid) == 2
    assert "2/2 valid" in rep.summary()


def test_validator_collects_errors_without_raising():
    rep = validate_news_events(
        [
            _raw(),  # ok
            _raw(sentiment=5.0),  # out of bounds
            _raw(event_type="gossip"),  # bad enum
            {"headline": "missing everything"},  # missing fields
            "not a dict",  # wrong type
            _raw(extra_field="invented"),  # unknown field
        ]
    )
    assert not rep.ok
    assert len(rep.valid) == 1
    assert len(rep.invalid) == 5
    idx = {item["index"] for item in rep.invalid}
    assert idx == {1, 2, 3, 4, 5}
    # error entries name the offending field
    fields_1 = {e["field"] for e in rep.invalid[0]["errors"]}
    assert "sentiment" in fields_1
    assert any(
        "extra_field" in e["message"] or e["field"] == "extra_field"
        for e in rep.invalid[4]["errors"]
    )
    print(rep.summary())


def test_validator_coerces_iso_strings():
    rep = validate_news_events([_raw(published_at="2026-10-18T14:30:00+00:00")])
    assert rep.ok
    assert rep.valid[0].published_at.tzinfo is not None


def test_db_roundtrip_of_validated_batch(tmp_path):
    from data_loader import NewsDB

    rep = validate_news_events(
        [_raw(), _raw(headline="Fed holds", dedup_key="r|2026-10-18|fed")]
    )
    assert rep.ok
    db = NewsDB(tmp_path / "v.sqlite3")
    ids = db.upsert_many(rep.valid)
    assert db.count() == 2 and len(ids) == 2
    db.close()


def test_news_event_timezone_maps_to_next_ny_trading_session(tmp_path):
    from reflexive.research.hidden.events import events_from_newsdb

    db = NewsDB(tmp_path / "news.sqlite3")
    # Sunday 22:00 UTC is Sunday 18:00 in New York: before Monday's session.
    db.upsert(_ev(published_at=datetime(2026, 10, 19, 2, tzinfo=UTC)))
    close = pd.DataFrame(
        {"SPY": [100.0, 101.0]},
        index=pd.to_datetime(["2026-10-19", "2026-10-20"]),
    )
    # This test checks NY session mapping for a PRESENT-day snapshot,
    # not a historically available Oct 19 decision. The mock article was
    # actually ingested now; require an explicit after-ingestion cutoff.
    events = events_from_newsdb(
        db,
        close,
        available_asof=datetime.now(UTC) + timedelta(minutes=1),
    )
    db.close()

    assert len(events) == 1
    assert events[0]["date"] == pd.Timestamp("2026-10-19")


def test_macro_alignment_is_point_in_time():
    """A revised CPI print is unavailable until its attested first-known time."""

    from hashlib import sha256

    from data_loader.macro_vintages import require_macro_redistributable
    from data_loader.market import align_macro_to_daily

    idx = pd.bdate_range("2026-01-01", "2026-03-02", tz="UTC")
    macro = pd.DataFrame(
        {"CPIAUCSL": [300.0, 310.0]},
        index=pd.to_datetime(["2025-12-31", "2026-01-31"], utc=True),
    )
    terms_hash = sha256(b"FRED ALFRED terms").hexdigest()

    def vintage(observation_date, value, published_at, revision_id):
        event_time = pd.Timestamp(observation_date, tz="UTC")
        published = pd.Timestamp(published_at)
        content_hash = sha256(
            f"CPIAUCSL|{event_time.isoformat()}|{value:.17g}".encode()
        ).hexdigest()
        return {
            "source_id": "FRED-ALFRED",
            "source_version": "ALFRED-v1",
            "series_id": "CPIAUCSL",
            "observation_id": f"CPIAUCSL|{event_time.isoformat()}",
            "event_time": event_time,
            "source_published_at": published,
            "first_available_at": published + pd.Timedelta(minutes=1),
            "ingested_at": published + pd.Timedelta(minutes=2),
            "revision_id": revision_id,
            "license_id": "FRED-ALFRED-terms",
            "license_terms_sha256": terms_hash,
            "redistribution_allowed": True,
            "attribution_required": True,
            "content_sha256": content_hash,
            "vendor_first_available_attested": True,
            "availability_evidence_sha256": sha256(
                f"ALFRED-attestation-{revision_id}".encode()
            ).hexdigest(),
            "value": value,
        }

    vintages = [
        vintage("2025-12-31", 300.0, "2026-01-12T12:00:00Z", "vintage-1"),
        vintage("2026-01-31", 310.0, "2026-02-12T12:00:00Z", "vintage-2"),
    ]
    out = align_macro_to_daily(
        macro, idx, vintage_records=vintages, decision_asof_index=idx
    )
    assert out.loc["2026-02-05", "CPIAUCSL"] == 300.0
    assert out.loc["2026-02-20", "CPIAUCSL"] == 310.0
    assert out.attrs["point_in_time_attested"] is True
    with pytest.raises(PermissionError, match="requires attribution"):
        require_macro_redistributable(out)
    require_macro_redistributable(out, attribution_provided=True)

    tampered_records = [
        {**record, "value": record["value"] + 1.0} for record in vintages
    ]
    with pytest.raises(ValueError, match="content hash does not match"):
        align_macro_to_daily(
            macro, idx, vintage_records=tampered_records, decision_asof_index=idx
        )

    restricted_records = [
        {**record, "redistribution_allowed": False} for record in vintages
    ]
    restricted = align_macro_to_daily(
        macro, idx, vintage_records=restricted_records, decision_asof_index=idx
    )
    with pytest.raises(PermissionError, match="does not authorize redistribution"):
        require_macro_redistributable(restricted)

    legacy = align_macro_to_daily(macro, idx, point_in_time=False)
    assert legacy.loc["2026-02-05", "CPIAUCSL"] == 310.0


def test_macro_point_in_time_alignment_rejects_unvintaged_provider_data():
    from data_loader.market import align_macro_to_daily

    idx = pd.bdate_range("2026-01-01", periods=5, tz="UTC")
    macro = pd.DataFrame({"CPIAUCSL": [300.0]}, index=[pd.Timestamp("2025-12-31", tz="UTC")])
    macro.attrs["vendor_vintages_attested"] = False
    with pytest.raises(ValueError, match="requires source-vintage receipts"):
        align_macro_to_daily(macro, idx)


def test_macro_revision_sweep_uses_latest_revision_available_at_each_decision():
    from hashlib import sha256

    from data_loader.market import align_macro_to_daily

    price_index = pd.date_range("2026-01-01", periods=5, tz="UTC")
    decisions = price_index + pd.Timedelta(days=1)
    macro = pd.DataFrame(
        {"CPIAUCSL": [300.0]},
        index=pd.DatetimeIndex(["2025-12-31"], tz="UTC"),
    )

    def revision(value, revision_id, published_at):
        event_time = pd.Timestamp("2025-12-31T00:00:00Z")
        published = pd.Timestamp(published_at)
        content_hash = sha256(
            f"CPIAUCSL|{event_time.isoformat()}|{value:.17g}".encode()
        ).hexdigest()
        return {
            "source_id": "FRED-ALFRED",
            "source_version": "ALFRED-v1",
            "series_id": "CPIAUCSL",
            "observation_id": f"CPIAUCSL|{event_time.isoformat()}",
            "event_time": event_time,
            "source_published_at": published,
            "first_available_at": published + pd.Timedelta(minutes=1),
            "ingested_at": published + pd.Timedelta(minutes=2),
            "revision_id": revision_id,
            "license_id": "FRED-ALFRED-terms",
            "license_terms_sha256": sha256(b"ALFRED terms").hexdigest(),
            "redistribution_allowed": True,
            "attribution_required": True,
            "content_sha256": content_hash,
            "vendor_first_available_attested": True,
            "availability_evidence_sha256": sha256(
                f"availability-{revision_id}".encode()
            ).hexdigest(),
            "value": value,
        }

    aligned = align_macro_to_daily(
        macro,
        price_index,
        vintage_records=[
            revision(300.0, "revision-1", "2026-01-01T12:00:00Z"),
            revision(310.0, "revision-2", "2026-01-03T12:00:00Z"),
        ],
        decision_asof_index=decisions,
        source_id="FRED-ALFRED",
    )
    assert aligned["CPIAUCSL"].tolist() == [300.0, 300.0, 310.0, 310.0, 310.0]
