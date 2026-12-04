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


def test_news_event_timezone_maps_to_next_ny_trading_session(tmp_path):
    from reflexive.research.hidden.events import events_from_newsdb

    db = NewsDB(tmp_path / "news.sqlite3", clock=lambda: datetime(
        2026, 10, 19, 4, tzinfo=timezone.utc))
    # Sunday 22:00 UTC is Sunday 18:00 in New York: before Monday's session.
    db.upsert(_ev(published_at=datetime(2026, 10, 19, 2, tzinfo=timezone.utc),
                  fetched_at=datetime(2026, 10, 19, 3, tzinfo=timezone.utc)))
    close = pd.DataFrame(
        {"SPY": [100.0, 101.0]},
        index=pd.to_datetime(["2026-10-19", "2026-10-20"]),
    )
    events = events_from_newsdb(db, close)
    db.close()

    assert len(events) == 1
    assert events[0]["date"] == pd.Timestamp("2026-10-19")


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


def test_news_replay_never_uses_late_ingested_headline(tmp_path):
    db = NewsDB(tmp_path / "asof.sqlite3", clock=lambda: datetime(
        2026, 11, 7, 14, tzinfo=timezone.utc))
    pub = datetime(2026, 11, 4, 13, tzinfo=timezone.utc)
    late = datetime(2026, 11, 7, 13, tzinfo=timezone.utc)
    db.upsert(_ev(published_at=pub, fetched_at=late,
                  dedup_key="late-nov4", headline="Story imported three days late"))
    cutoff = datetime(2026, 11, 5, 21, tzinfo=timezone.utc)
    assert db.query(available_asof=cutoff) == []
    assert db.query(available_asof=late) == []  # not yet ingested at 13:00
    assert len(db.query(available_asof=late + timedelta(hours=2))) == 1
    db.close()


def test_historical_news_replay_filters_future_ingest_even_if_pub_is_past(tmp_path):
    from reflexive.research.hidden.events import events_from_newsdb

    db = NewsDB(tmp_path / "research.sqlite3")
    db.upsert(_ev(
        published_at=datetime(2026, 10, 19, 2, tzinfo=timezone.utc),
        fetched_at=datetime(2026, 10, 22, 14, tzinfo=timezone.utc),
        dedup_key="late-sunday-news"))
    close = pd.DataFrame({"SPY": [100.0, 101.0]},
                         index=pd.to_datetime(["2026-10-19", "2026-10-20"]))
    assert not events_from_newsdb(db, close)
    db.close()


def test_news_revisions_preserve_prior_asof_version(tmp_path):
    db = NewsDB(tmp_path / "revisions.sqlite3",
                clock=lambda: datetime(2026, 11, 5, 15, tzinfo=timezone.utc))
    original = _ev(
        published_at=datetime(2026, 11, 4, 13, tzinfo=timezone.utc),
        fetched_at=datetime(2026, 11, 4, 14, tzinfo=timezone.utc),
        dedup_key="revised-story", sentiment=-0.8)
    db.upsert(original)
    first = datetime(2026, 11, 5, 20, tzinfo=timezone.utc)
    assert db.query(available_asof=first)[0].sentiment == -0.8
    db._clock = lambda: datetime(2026, 11, 8, 15, tzinfo=timezone.utc)
    db.upsert(original.model_copy(update={"sentiment": 0.5}))
    assert db.query()[0].sentiment == 0.5
    assert db.query(available_asof=first)[0].sentiment == -0.8
    later = datetime(2026, 11, 9, 15, tzinfo=timezone.utc)
    assert db.query(available_asof=later)[0].sentiment == 0.5
    count = db.conn.execute("SELECT count(*) FROM news_event_revisions").fetchone()[0]
    assert count == 2
    import sqlite3
    with pytest.raises(sqlite3.IntegrityError):
        db.conn.execute("DELETE FROM news_event_revisions")
    db.close()


def test_legacy_news_backfill_never_assumes_historical_availability(tmp_path):
    path = tmp_path / "legacy.sqlite3"
    db = NewsDB(path)
    event = _ev(
        published_at=datetime(2026, 10, 1, tzinfo=timezone.utc),
        fetched_at=datetime(2026, 10, 1, 1, tzinfo=timezone.utc),
        dedup_key="legacy")
    db.upsert(event)
    db.conn.execute("DROP TABLE news_event_revisions")
    db.conn.commit()
    db.close()
    # Migrating old rows cannot invent old ingestion timestamps.
    db = NewsDB(path)
    assert db.query(available_asof=datetime(
        2026, 10, 2, tzinfo=timezone.utc)) == []
    assert len(db.query()) == 1
    db.close()


def test_historical_daily_news_factor_uses_version_available_at_each_close(tmp_path):
    db = NewsDB(tmp_path / "factor.sqlite3", clock=lambda: datetime(
        2026, 11, 4, 15, tzinfo=timezone.utc))
    initial = _ev(
        published_at=datetime(2026, 11, 4, 13, tzinfo=timezone.utc),
        fetched_at=datetime(2026, 11, 4, 14, tzinfo=timezone.utc),
        dedup_key="versioned-factor", sentiment=-0.8)
    db.upsert(initial)
    db._clock = lambda: datetime(2026, 11, 6, 18, tzinfo=timezone.utc)
    db.upsert(initial.model_copy(update={"sentiment": 0.9}))
    index = pd.to_datetime(["2026-11-03", "2026-11-04",
                            "2026-11-05", "2026-11-06"])
    scores = factor_news_sentiment(db, index)
    assert scores.loc["2026-11-03", "news_sentiment"] == 0.0
    assert scores.loc["2026-11-04", "news_sentiment"] == pytest.approx(-0.8)
    assert scores.loc["2026-11-05", "news_sentiment"] == pytest.approx(-0.8)
    assert scores.loc["2026-11-06", "news_sentiment"] == pytest.approx(0.9)
    db.close()


def test_news_clock_rollback_cannot_rewrite_earlier_asof(tmp_path):
    db = NewsDB(tmp_path / "clock.sqlite3",
                clock=lambda: datetime(2026, 11, 7, 15, tzinfo=timezone.utc))
    source = _ev(
        dedup_key="pit-rollback", headline="Original signal",
        published_at=datetime(2026, 11, 4, 13, tzinfo=timezone.utc),
        fetched_at=datetime(2026, 11, 4, 14, tzinfo=timezone.utc),
        sentiment=-0.8,
    )
    db.upsert(source)
    prior = db.query(available_asof=datetime(
        2026, 11, 6, 21, tzinfo=timezone.utc))
    assert prior == []
    db._clock = lambda: datetime(2026, 11, 5, 20, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="clock moved backward"):
        db.upsert(source.model_copy(update={"sentiment": 0.8}))
    assert db.query(available_asof=datetime(
        2026, 11, 8, 21, tzinfo=timezone.utc))[0].sentiment == -0.8
    assert db.conn.execute("SELECT count(*) FROM news_event_revisions").fetchone()[0] == 1
    db.close()


def test_news_batch_is_all_or_none_with_unvalidated_model_copy(tmp_path):
    db = NewsDB(tmp_path / "atomic.sqlite3")
    first = _ev(dedup_key="valid-in-batch")
    adversarial = _ev(dedup_key="invalid-in-batch").model_copy(
        update={"sentiment": float("nan")})
    with pytest.raises(Exception):
        db.upsert_many([first, adversarial])
    assert db.count() == 0
    assert db.conn.execute("SELECT count(*) FROM news_event_revisions").fetchone()[0] == 0
    assert len(db.upsert_many([first, first])) == 2
    assert db.count() == 1
    assert db.conn.execute("SELECT count(*) FROM news_event_revisions").fetchone()[0] == 1
    db.close()


def test_news_identity_and_source_time_cannot_mutate_silently(tmp_path):
    db = NewsDB(tmp_path / "identity.sqlite3")
    original = _ev(dedup_key="unchanging-source-id")
    db.upsert(original)
    with pytest.raises(ValueError, match="dedup identity"):
        db.upsert(original.model_copy(update={"id": "forged-other-id"}))
    with pytest.raises(ValueError, match="source availability"):
        db.upsert(original.model_copy(update={
            "published_at": original.fetched_at + timedelta(days=1)}))
    assert db.count() == 1
    assert db.conn.execute("SELECT count(*) FROM news_event_revisions").fetchone()[0] == 1
    db.close()


def test_news_latest_query_filters_offsets_and_entities_before_limit(tmp_path):
    db = NewsDB(tmp_path / "timezones.sqlite3")
    clock = datetime.now(timezone.utc)
    db.upsert(_ev(dedup_key="other", entities=["BTC"],
                  headline="Other instrument",
                  published_at=clock - timedelta(hours=4)))
    db.upsert(_ev(dedup_key="wanted", entities=["SPY"],
                  headline="Relevant instrument",
                  published_at=(clock - timedelta(hours=2)).astimezone(
                      timezone(timedelta(hours=-7)))))
    db.upsert(_ev(dedup_key="too-old", entities=["SPY"],
                  headline="Outside bounded range",
                  published_at=clock - timedelta(days=5)))
    eligible = db.query(since=clock - timedelta(days=1),
                        entities=["SPY"], limit=1)
    assert len(eligible) == 1
    assert eligible[0].dedup_key == "wanted"
    db.close()


def test_news_source_rejects_naive_or_date_only_historical_timestamps():
    from pydantic import ValidationError
    for invalid in ("2026-11-04T13:00:00", "2026-11-04"):
        with pytest.raises(ValidationError, match="explicit UTC offset"):
            _ev(published_at=invalid)
    with pytest.raises(ValidationError, match="explicit UTC offset"):
        _ev(fetched_at=datetime(2026, 11, 4, 14))


def test_news_historical_readonly_reopen_allows_past_clock_but_not_writes(tmp_path):
    path = tmp_path / "past-replay.sqlite3"
    event = _ev(
        dedup_key="older-observed-story",
        published_at=datetime(2026, 11, 4, 13, tzinfo=timezone.utc),
        fetched_at=datetime(2026, 11, 4, 14, tzinfo=timezone.utc),
    )
    db = NewsDB(path, clock=lambda: datetime(
        2026, 11, 8, 12, tzinfo=timezone.utc))
    db.upsert(event)
    db.close()
    old = NewsDB(path, clock=lambda: datetime(
        2026, 11, 5, 12, tzinfo=timezone.utc))
    assert old.query(available_asof=datetime(
        2026, 11, 5, 21, tzinfo=timezone.utc)) == []
    with pytest.raises(ValueError, match="clock moved backward"):
        old.upsert(event.model_copy(update={"sentiment": 0.4}))
    old.close()


def test_news_revision_receipts_are_selected_asof_not_backdated_to_publication(tmp_path):
    from reflexive.research.hidden.events import events_from_newsdb

    now = [datetime(2026, 11, 4, 15, tzinfo=timezone.utc)]
    db = NewsDB(tmp_path / "case.sqlite3", clock=lambda: now[0])
    original = _ev(
        published_at=datetime(2026, 11, 4, 13, tzinfo=timezone.utc),
        fetched_at=datetime(2026, 11, 4, 14, tzinfo=timezone.utc),
        dedup_key="news-before-next-session", headline="Original headline")
    db.upsert(original)
    prices = pd.DataFrame({"SPY": [100.0] * 4},
                          index=pd.to_datetime(["2026-11-04", "2026-11-05",
                                                "2026-11-06", "2026-11-09"]))
    nov5 = datetime(2026, 11, 5, 21, tzinfo=timezone.utc)
    old = db.query_with_receipts(available_asof=nov5)
    assert len(old) == 1
    assert old[0][0].headline == "Original headline"
    assert old[0][1] == now[0]
    assert [e["date"] for e in events_from_newsdb(db, prices.iloc[:2])] == [
        pd.Timestamp("2026-11-05")]

    # A correction first recorded after the Nov 5 session must not get
    # attributed to the Nov 5 response just because published_at is old.
    now[0] = datetime(2026, 11, 6, 15, tzinfo=timezone.utc)
    db.upsert(original.model_copy(update={"headline": "Correction Nov 6"}))
    latest = db.query_with_receipts(available_asof=datetime(
        2026, 11, 9, 21, tzinfo=timezone.utc))
    assert latest[0][0].headline == "Correction Nov 6"
    assert latest[0][1] == now[0]
    assert not events_from_newsdb(db, prices)
    assert [e["date"] for e in events_from_newsdb(db, prices.iloc[:2])] == [
        pd.Timestamp("2026-11-05")]
    db.close()


def test_late_imported_news_never_rewrites_old_response_as_fresh_event(tmp_path):
    from reflexive.research.hidden.events import events_from_newsdb

    db = NewsDB(tmp_path / "late-event.sqlite3", clock=lambda: datetime(
        2026, 11, 7, 14, tzinfo=timezone.utc))
    db.upsert(_ev(
        published_at=datetime(2026, 11, 4, 13, tzinfo=timezone.utc),
        fetched_at=datetime(2026, 11, 7, 13, tzinfo=timezone.utc),
        headline="Late story retrospectively linked to Nov 5",
        dedup_key="backfilled-nov4-story"))
    prices = pd.DataFrame({"SPY": [100.0] * 4},
                          index=pd.to_datetime(["2026-11-04", "2026-11-05",
                                                "2026-11-06", "2026-11-09"]))
    assert db.query(available_asof=datetime(2026, 11, 9, 21,
                                           tzinfo=timezone.utc))
    assert events_from_newsdb(db, prices) == []
    db.close()



def test_historical_daily_sentiment_refuses_hindsight_revisions(tmp_path):
    """A dated sentiment view must not silently use the latest news version."""
    db = NewsDB(tmp_path / "daily-pit.sqlite3", clock=lambda: datetime(
        2026, 11, 5, 15, tzinfo=timezone.utc))
    publication = datetime(2026, 11, 4, 13, tzinfo=timezone.utc)
    fetched = datetime(2026, 11, 4, 14, tzinfo=timezone.utc)
    first = _ev(published_at=publication, fetched_at=fetched,
                dedup_key="pit-daily-forecast", sentiment=-0.8)
    db.upsert(first)
    nov5 = datetime(2026, 11, 5, 21, tzinfo=timezone.utc)
    nov9 = datetime(2026, 11, 9, 21, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="requires available_asof"):
        daily_sentiment(db, end=nov5)

    historic = daily_sentiment(db, end=nov5, available_asof=nov5)
    assert historic.iloc[0] == pytest.approx(-0.8)
    db._clock = lambda: datetime(2026, 11, 8, 15, tzinfo=timezone.utc)
    db.upsert(first.model_copy(update={"sentiment": 0.6}))
    assert daily_sentiment(db, end=nov5, available_asof=nov5).equals(historic)
    assert daily_sentiment(db, end=nov9, available_asof=nov9).iloc[0] == pytest.approx(0.6)
    with pytest.raises(ValueError, match="cannot follow historical end"):
        daily_sentiment(db, end=nov5, available_asof=nov9)
    db.close()


def test_historical_daily_sentiment_excludes_late_imported_story(tmp_path):
    db = NewsDB(tmp_path / "late-pit.sqlite3", clock=lambda: datetime(
        2026, 11, 7, 18, tzinfo=timezone.utc))
    db.upsert(_ev(
        published_at=datetime(2026, 11, 4, 12, tzinfo=timezone.utc),
        fetched_at=datetime(2026, 11, 7, 17, tzinfo=timezone.utc),
        dedup_key="late-import-for-historical-daily"))
    cutoff = datetime(2026, 11, 5, 21, tzinfo=timezone.utc)
    assert daily_sentiment(db, end=cutoff, available_asof=cutoff).empty
    db.close()



def test_privileged_news_timestamp_backdating_cannot_pass_receipt_hash(tmp_path):
    """Even after dropping a local trigger, an unchanged payload hash is insufficient."""
    from datetime import UTC
    db = NewsDB(tmp_path / "receipt-tampering.db",
                clock=lambda: datetime(2026, 11, 8, 15, tzinfo=UTC))
    pub = datetime(2026, 11, 4, 13, tzinfo=UTC)
    ev = _ev(published_at=pub,
             fetched_at=datetime(2026, 11, 7, 12, tzinfo=UTC),
             dedup_key="timing-manipulation")
    db.upsert(ev)
    assert db.query(available_asof=datetime(2026, 11, 5, 21, tzinfo=UTC)) == []
    db.conn.execute("DROP TRIGGER news_revisions_no_update")
    db.conn.execute(
        "UPDATE news_event_revisions SET recorded_at=?",
        ("2026-11-05T20:00:00+00:00",))
    db.conn.commit()
    with pytest.raises(ValueError, match="news revision receipt integrity"):
        db.query(available_asof=datetime(2026, 11, 9, 21, tzinfo=UTC))
    # A normal retry cannot silently adopt the compromised receipt.
    with pytest.raises(ValueError, match="news revision receipt integrity"):
        db.upsert(ev)
    db.close()


def test_legacy_news_revision_receipts_without_timestamp_binding_quarantine(tmp_path):
    import sqlite3

    path = tmp_path / "legacy-news.db"
    old = sqlite3.connect(path)
    old.execute(
        "CREATE TABLE news_event_revisions ("
        "revision_id INTEGER PRIMARY KEY, dedup_key TEXT, event_id TEXT, "
        "recorded_at TEXT, payload_sha256 TEXT, payload TEXT)")
    old.execute(
        "INSERT INTO news_event_revisions VALUES "
        "(1,'story','id','2026-11-05T20:00:00+00:00','hash','{}')")
    old.commit()
    old.close()
    with pytest.raises(ValueError, match="quarantine and reimport"):
        NewsDB(path)
