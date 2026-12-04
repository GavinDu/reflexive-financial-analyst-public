"""#186: news publication dates cannot backfill first-availability evidence."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.discovery.detectors import (
    _observed_news_clock,
    detect_anomalies,
)
from reflexive.research.discovery.news import detect_news_events


def _story(**updates):
    return {
        "published_at": "2026-11-04T10:00:00Z",
        "fetched_at": "2026-11-07T14:00:00Z",
        "headline": "Gold demand changes sharply after central bank purchases",
        "source": "Unverified Wire", "entities": ["GLD"],
        "event_id": "late-news", "severity": 0.8,
        "dedup_key": "one",
    } | updates


def test_late_fetched_old_publication_invisible_before_first_observed_clock():
    story = _story()
    assert detect_news_events(
        [story], asof="2026-11-05T12:00:00Z",
        max_age_hours=72) == []
    later = detect_news_events(
        [story], asof="2026-11-08T12:00:00Z",
        max_age_hours=72)
    assert len(later) == 1
    assert later[0]["first_observed_at"] == "2026-11-07T14:00:00+00:00"
    assert "not_independent_confirmation" in later[0]["interpretation"]


@pytest.mark.parametrize("bad", [
    {"fetched_at": None},
    {"fetched_at": "2026-11-07T14:00:00"},
    {"fetched_at": "bad"},
    {"fetched_at": False},
    {"published_at": "2026-11-04T10:00:00"},
    {"published_at": "2026-11-09T10:00:00Z"},
    {"available_at": "2026-11-04T10:00:00Z"},
    {"available_at": "2026-11-07T12:00:00Z"},
])
def test_invalid_naive_or_backdated_first_known_rejected(bad):
    story = _story(**bad)
    assert _observed_news_clock(story) is None
    assert detect_news_events([story], asof="2026-11-08T12:00:00Z",
                              max_age_hours=72) == []


def test_publisher_only_story_is_not_an_asof_observation():
    story = _story()
    del story["fetched_at"]
    assert _observed_news_clock(story) is None
    assert detect_news_events([story], asof="2026-11-05T12:00:00Z") == []


def test_independent_recorded_available_at_without_fetch_is_allowed_for_local_replay():
    story = _story(available_at="2026-11-07T14:00:00Z")
    del story["fetched_at"]
    result = detect_news_events(
        [story], asof="2026-11-08T12:00:00Z",
        max_age_hours=72)
    assert len(result) == 1
    assert result[0]["first_observed_at"] == "2026-11-07T14:00:00+00:00"


def _anomalous_marks():
    dates = pd.date_range("2026-11-01T00:00:00Z", periods=41, freq="h")
    fluctuation = 0.0005 * np.sin(np.arange(len(dates)) * 1.6)
    gld = 100 * np.cumprod(1 + fluctuation)
    gld[-1] *= .8
    return pd.DataFrame(
        {"GLD": gld, "SPY": 400 * np.cumprod(
            1 + 0.0005 * np.cos(np.arange(len(dates)) / 3))},
        index=dates,
    )


def test_price_anomaly_context_must_not_backfill_future_news_reference():
    close = _anomalous_marks()
    t = close.index[-1]
    future = _story(
        published_at=(t - pd.Timedelta(hours=20)).isoformat(),
        fetched_at=(t + pd.Timedelta(hours=4)).isoformat(),
        dedup_key="future",
    )
    base = detect_anomalies(close, asof=t.isoformat(), threshold=3)
    changed = detect_anomalies(close, asof=t.isoformat(),
                               threshold=3, news=[future])
    assert base
    assert changed == base
    # No inferred provenance when only published_at is supplied.
    publisher_only = dict(future)
    del publisher_only["fetched_at"]
    assert detect_anomalies(close, asof=t.isoformat(),
                            threshold=3, news=[publisher_only]) == base
    known = _story(
        published_at=(t - pd.Timedelta(hours=20)).isoformat(),
        fetched_at=(t - pd.Timedelta(hours=1)).isoformat(),
        # The anomaly linker uses the explicit event_id before dedup_key.
        event_id="known", dedup_key="known",
    )
    with_known = detect_anomalies(close, asof=t.isoformat(),
                                  threshold=3, news=[known])
    assert any("known" in event["news_refs"] for event in with_known)


def test_consistent_local_revision_and_fetch_clock_prevent_earlier_asof_view():
    one = _story(available_at="2026-11-07T14:00:00Z")
    assert _observed_news_clock(one) == pd.Timestamp("2026-11-07T14:00:00Z")
    assert detect_news_events([one], asof="2026-11-05T00:00:00Z") == []
