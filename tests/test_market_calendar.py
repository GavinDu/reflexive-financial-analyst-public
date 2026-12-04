"""Venue-specific as-of schedule tests: DST, holidays, half-day, crypto."""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest

from data_loader import EventType, NewsDB, NewsEvent
from data_loader.market_calendar import VenueCalendar
from reflexive.core.factors import factor_news_sentiment


def _calendar():
    return VenueCalendar({
        "schema": "rfa/venue-calendar/1",
        "source": "synthetic_test_calendar_not_official_exchange_schedule",
        "version": "fixture-2026",
        "recorded_at": "2026-01-01T00:00:00Z",
        "sessions": [
            {"venue": "XNYS", "date": "2026-03-06", "status": "open",
             "recorded_at": "2026-01-02T00:00:00Z",
             "timezone": "America/New_York",
             "opens_local": "09:30", "closes_local": "16:00"},
            {"venue": "XNYS", "date": "2026-03-09", "status": "open",
             "recorded_at": "2026-01-02T00:00:00Z",
             "timezone": "America/New_York",
             "opens_local": "09:30", "closes_local": "16:00"},
            {"venue": "XNYS", "date": "2026-11-26", "status": "closed",
             "recorded_at": "2026-01-02T00:00:00Z"},
            {"venue": "XNYS", "date": "2026-11-27", "status": "open",
             "recorded_at": "2026-01-02T00:00:00Z",
             "timezone": "America/New_York",
             "opens_local": "09:30", "closes_local": "13:00"},
        ],
    })


def test_exchange_dst_offsets_and_early_close():
    c = _calendar()
    assert c.observed_at("2026-03-06", venue="XNYS").isoformat() == "2026-03-06T21:00:00+00:00"
    assert c.observed_at("2026-03-09", venue="XNYS").isoformat() == "2026-03-09T20:00:00+00:00"
    assert c.observed_at("2026-11-27", venue="XNYS").isoformat() == "2026-11-27T18:00:00+00:00"
    assert len(c.source_sha256) == 64


def test_calendar_missing_or_closed_fails_instead_of_fabricating_close():
    c = _calendar()
    with pytest.raises(ValueError, match="market closed"):
        c.close_at("2026-11-26", venue="XNYS",
                   decision_asof="2026-11-27T00:00:00Z")
    with pytest.raises(ValueError, match="missing venue session"):
        c.close_at("2026-11-30", venue="XNYS",
                   decision_asof="2026-12-01T00:00:00Z")
    with pytest.raises(ValueError, match="not yet observable"):
        c.close_at("2026-11-27", venue="XNYS",
                   decision_asof="2026-11-27T17:00:00Z")


def test_crypto_cutoffs_cover_weekends_independent_of_equity_exchange():
    c = _calendar()
    close = c.close_at("2026-11-28", venue="CRYPTO_UTC",
                       decision_asof="2026-11-29T01:00:00Z")
    assert close.isoformat() == "2026-11-29T00:00:00+00:00"
    with pytest.raises(ValueError, match="not yet observable"):
        c.close_at("2026-11-28", venue="CRYPTO_UTC",
                   decision_asof="2026-11-28T19:00:00Z")


def test_exchange_session_added_after_historical_date_is_not_backdated():
    rows = _calendar()._raw
    rows["sessions"][-1]["recorded_at"] = "2026-11-29T15:00:00Z"
    calendar = VenueCalendar(rows)
    with pytest.raises(ValueError, match="not recorded"):
        calendar.observed_at("2026-11-27", venue="XNYS")


def test_halfday_news_after_early_close_excluded_from_history(tmp_path):
    clock = lambda: datetime(2026, 11, 27, 19, tzinfo=timezone.utc)
    db = NewsDB(tmp_path / "news.sqlite3", clock=clock)
    story = NewsEvent(
        published_at=datetime(2026, 11, 27, 18, 10, tzinfo=timezone.utc),
        fetched_at=datetime(2026, 11, 27, 18, 11, tzinfo=timezone.utc),
        source="synthetic test wire", headline="Late afternoon shock",
        summary="Headline after half-day market close",
        entities=["SPY"], event_type=EventType.MACRO,
        sentiment=-0.8, severity=1, reliability=1,
        dedup_key="halfday-late-event",
    )
    db.upsert(story)
    idx = pd.to_datetime(["2026-11-27"])
    verified = factor_news_sentiment(
        db, idx, session_calendar=_calendar(),
        venue="XNYS", strict_calendar=True)
    assert verified.iloc[0]["news_sentiment"] == 0.0
    with pytest.raises(ValueError, match="explicit session calendar"):
        factor_news_sentiment(db, idx, strict_calendar=True)
    db.close()


def test_calendar_rejects_duplicate_sessions_and_naive_clock():
    raw = _calendar()._raw
    raw["sessions"].append(dict(raw["sessions"][0]))
    with pytest.raises(ValueError, match="duplicate"):
        VenueCalendar(raw)
    with pytest.raises(ValueError, match="explicit timezone"):
        _calendar().close_at("2026-11-27", venue="XNYS",
                             decision_asof=datetime(2026, 11, 27, 20))


def test_calendar_cli_reports_exact_venue_cutoff_without_permission(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path
    manifest = tmp_path / "calendar.json"
    manifest.write_text(json.dumps(_calendar()._raw))
    doc = {"schema": "rfa/1", "asof": "2026-11-27T19:00:00Z"}
    command = [sys.executable, "scripts/rfa-calendar",
               "--calendar", str(manifest),
               "--venue", "XNYS", "--session-date", "2026-11-27"]
    run = subprocess.run(
        command, cwd=Path(__file__).resolve().parents[1],
        input=json.dumps(doc), text=True, capture_output=True, check=True)
    result = json.loads(run.stdout)
    assert result["calendar"]["close_at_utc"] == "2026-11-27T18:00:00+00:00"
    assert result["calendar"]["broker_execution_allowed"] is False
    assert result["calendar"]["upstream_calendar_attested"] is False
