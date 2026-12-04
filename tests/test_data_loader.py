"""Tests for the decoupled news DB: schema, dedup, queries, core wiring."""
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
from pydantic import ValidationError

from data_loader import (EventType, NewsDB, NewsEvent, daily_sentiment,
                              top_news_events)
from reflexive.core.factors import factor_news_sentiment
from reflexive.core.state import attach_news_sentiment, build_state_from_frames, make_synthetic_bars
from reflexive.platform.daily import render_briefing


def _ev(**kw):
    base = dict(
        published_at=datetime.now(timezone.utc) - timedelta(hours=2),
        source="Reuters",
        headline="Brent spikes on Hormuz disruption",
        summary="Two tankers struck; Brent +5%.",
        entities=["BZ=F", "SPY"],
        event_type=EventType.ENERGY,
        sentiment=-0.6,
        severity=0.8,
        reliability=0.9,
        dedup_key="reuters|2026-10-18|brent-spikes-hormuz",
    )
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
    db.upsert(_ev(headline="Fed holds rates", event_type=EventType.MACRO,
                  entities=["SPY"], sentiment=0.1, severity=0.3,
                  dedup_key="reuters|2026-10-18|fed-holds"))
    db.upsert(_ev(headline="Old story", severity=0.9,
                  published_at=datetime.now(timezone.utc) - timedelta(days=30),
                  dedup_key="reuters|2026-09-18|old-story"))
    assert len(db.query(entities=["BZ=F"])) == 2  # both energy rows
    assert len(db.query(event_types=[EventType.MACRO])) == 1
    assert len(db.query(min_severity=0.7)) == 2
    assert len(db.query(since=datetime.now(timezone.utc) - timedelta(days=7))) == 2
    db.close()


def test_daily_sentiment_severity_weighted(tmp_path):
    db = NewsDB(tmp_path / "n.sqlite3")
    day = datetime.now(timezone.utc)
    db.upsert(_ev(sentiment=-1.0, severity=1.0, published_at=day,
                  dedup_key="a|1"))
    db.upsert(_ev(sentiment=+1.0, severity=0.25, published_at=day,
                  headline="Minor bullish note", dedup_key="a|2"))
    s = daily_sentiment(db)
    # (-1*1 + 1*0.25) / 1.25 = -0.6
    assert abs(s.iloc[-1] - (-0.6)) < 1e-9
    db.close()
    assert daily_sentiment(NewsDB(tmp_path / "empty.sqlite3")).empty


def test_factor_news_sentiment_empty_db(tmp_path):
    idx = pd.bdate_range("2026-01-01", periods=10)
    out = factor_news_sentiment(NewsDB(tmp_path / "e.sqlite3"), idx)
    assert out.empty


def test_attach_news_sentiment_missing_db_unchanged():
    syn = make_synthetic_bars(["SPY"])
    st = build_state_from_frames(syn["close"], syn["volume"], syn["ohlc"],
                                 syn["macro"])
    before = set(st.factors)
    out = attach_news_sentiment(st, db_path="/nonexistent/news.sqlite3")
    assert set(out.factors) == before
    assert "news" not in out.factors


def test_attach_news_sentiment_seeded(tmp_path):
    db = NewsDB(tmp_path / "n.sqlite3")
    for i in range(5):
        db.upsert(_ev(headline=f"Story {i}",
                      published_at=datetime.now(timezone.utc) - timedelta(days=i),
                      dedup_key=f"reuters|2026-10-1{i}|story-{i}"))
    db.close()
    syn = make_synthetic_bars(["SPY"])
    st = build_state_from_frames(syn["close"], syn["volume"], syn["ohlc"],
                                 syn["macro"])
    out = attach_news_sentiment(st, db_path=tmp_path / "n.sqlite3")
    assert "news" in out.factors
    assert "news_sentiment" in out.factors["news"].columns
    assert "news_sentiment" in out.factors["expectations"].columns


def test_top_news_events_missing_db():
    assert top_news_events("/nonexistent/news.sqlite3") == []


def _briefing_result(news_events):
    return {
        "date": "2026-10-18", "asof": "2026-10-17", "errors": [],
        "holdings_summary": {"total_market_value": 360000, "n_positions": 2,
                             "total_unrealized": 0, "total_unrealized_pct": 0.0,
                             "largest_position": "IAU", "largest_weight": 0.44},
        "positions": [], "regime": "expansion", "repricing_probability": 0.45,
        "top_mispricings": [], "portfolio_risk": {}, "net_worth": None,
        "energy_shock_watch": False, "recent_shocks": [],
        "news_events": news_events, "live_features": [],
    }


def test_briefing_news_section_fallback():
    md = render_briefing(_briefing_result([]))
    assert "no agent-fed events in the news DB yet" in md


def test_briefing_news_section_lists_events():
    md = render_briefing(_briefing_result([{
        "published_at": "2026-10-18", "source": "Reuters",
        "headline": "Brent spikes on Hormuz disruption",
        "event_type": "energy", "sentiment": -0.6, "severity": 0.8,
        "entities": ["BZ=F"]}]))
    assert "Brent spikes on Hormuz disruption" in md
    assert "▼" in md  # negative sentiment arrow


# ---------------------------------------------------------------------------
# Contract validator
# ---------------------------------------------------------------------------

from data_loader import ValidationReport, validate_news_events


def _raw(**kw):
    from datetime import datetime, timezone
    base = dict(
        published_at=datetime.now(timezone.utc).isoformat(),
        source="Reuters",
        headline="Brent spikes on Hormuz disruption",
        entities=["BZ=F"],
        event_type="energy",
        sentiment=-0.6,
        severity=0.8,
        reliability=0.9,
        dedup_key="reuters|2026-10-18|brent-spikes",
    )
    base.update(kw)
    return base


def test_validator_accepts_clean_batch():
    rep = validate_news_events([_raw(), _raw(headline="Fed holds",
                                            dedup_key="reuters|2026-10-18|fed")])
    assert rep.ok
    assert len(rep.valid) == 2
    assert "2/2 valid" in rep.summary()


def test_validator_collects_errors_without_raising():
    rep = validate_news_events([
        _raw(),                                            # ok
        _raw(sentiment=5.0),                               # out of bounds
        _raw(event_type="gossip"),                          # bad enum
        {"headline": "missing everything"},                 # missing fields
        "not a dict",                                       # wrong type
        _raw(extra_field="invented"),                       # unknown field
    ])
    assert not rep.ok
    assert len(rep.valid) == 1
    assert len(rep.invalid) == 5
    idx = {item["index"] for item in rep.invalid}
    assert idx == {1, 2, 3, 4, 5}
    # error entries name the offending field
    fields_1 = {e["field"] for e in rep.invalid[0]["errors"]}
    assert "sentiment" in fields_1
    assert any("extra_field" in e["message"] or e["field"] == "extra_field"
               for e in rep.invalid[4]["errors"])
    print(rep.summary())


def test_validator_coerces_iso_strings():
    rep = validate_news_events([_raw(published_at="2026-10-18T14:30:00+00:00")])
    assert rep.ok
    assert rep.valid[0].published_at.tzinfo is not None


def test_db_roundtrip_of_validated_batch(tmp_path):
    from data_loader import NewsDB
    rep = validate_news_events([_raw(), _raw(headline="Fed holds",
                                            dedup_key="r|2026-10-18|fed")])
    assert rep.ok
    db = NewsDB(tmp_path / "v.sqlite3")
    ids = db.upsert_many(rep.valid)
    assert db.count() == 2 and len(ids) == 2
    db.close()


def test_news_event_timezone_maps_to_first_source_observed_venue_session(tmp_path):
    from data_loader.market_calendar import ObservedClose, VenueCalendar
    from reflexive.research.hidden.events import events_from_newsdb

    # Oct 19 02:00 UTC is Oct 18 Sunday 22:00 New York; Monday EOD
    # is the first explicitly scheduled future equity bar, not a
    # nominal midnight UTC publication-date inference.
    issued = datetime(2026, 10, 19, 2, tzinfo=timezone.utc)
    imported = datetime(2026, 10, 19, 2, 1, tzinfo=timezone.utc)
    db = NewsDB(tmp_path / "news.sqlite3", clock=lambda: imported)
    db.upsert(_ev(published_at=issued, fetched_at=issued))

    days = pd.DatetimeIndex(["2026-10-19", "2026-10-20"])
    index = (days.tz_localize("America/New_York")
             + pd.Timedelta(hours=16)).tz_convert("UTC")
    close = pd.DataFrame({"SPY": [100.0, 101.0]}, index=index)
    calendar = VenueCalendar({
        "schema": "rfa/venue-calendar/1", "source": "synthetic-test",
        "version": "test-event-clock/1",
        "recorded_at": "2026-10-16T00:00:00+00:00",
        "instruments": {"SPY": "XNYS"},
        "sessions": [
            {"venue": "XNYS", "date": day.date().isoformat(),
             "recorded_at": "2026-10-16T00:00:00+00:00",
             "status": "open", "timezone": "America/New_York",
             "opens_local": "09:30", "closes_local": "16:00"}
            for day in days
        ],
    })
    bars = [
        ObservedClose(
            instrument="SPY",
            session_date=stamp.tz_convert("America/New_York").date().isoformat(),
            observed_at=stamp.isoformat(),
            first_available_at=stamp.isoformat(),
            price=float(close.at[stamp, "SPY"]), source_id="synthetic-fixture",
        )
        for stamp in index
    ]
    events = events_from_newsdb(
        db, close, available_asof=datetime(2026, 10, 20, 23,
                                           tzinfo=timezone.utc),
        venue_calendar=calendar, observed_bars=bars,
        reference_asset="SPY",
    )
    db.close()
    assert len(events) == 1
    assert events[0]["date"] == index[0]
    assert events[0]["first_known_at"] == imported.isoformat()
    assert events[0]["original_publisher_receipt_attested"] is False


def test_macro_alignment_is_point_in_time():
    """A macro print must not appear before its release lag elapses
    (2026-10-23, production-review #1): CPI observed Jan 31 is published
    ~Feb 12, so features on Feb 5 must still show the prior print."""
    from data_loader.market import align_macro_to_daily
    idx = pd.bdate_range("2026-01-01", "2026-03-02")
    macro = pd.DataFrame(
        {"CPIAUCSL": [300.0, 310.0]},
        index=pd.to_datetime(["2025-12-31", "2026-01-31"]))
    out = align_macro_to_daily(macro, idx)
    assert out.loc["2026-02-05", "CPIAUCSL"] == 300.0   # not yet released
    assert out.loc["2026-02-20", "CPIAUCSL"] == 310.0   # released Feb 12
    legacy = align_macro_to_daily(macro, idx, point_in_time=False)
    assert legacy.loc["2026-02-05", "CPIAUCSL"] == 310.0  # the old leak
