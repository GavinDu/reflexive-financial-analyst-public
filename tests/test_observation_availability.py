"""PIT cutoff regression: late imports, revisions, timezone and stale inputs."""
from copy import deepcopy

import pytest

from data_loader.availability import verify_observation_availability


BASE = {
    "event_time": "2026-11-04T09:00:00-05:00",
    "source_published_at": "2026-11-04T09:01:00-05:00",
    "first_available_at": "2026-11-04T09:02:00-05:00",
    "ingested_at": "2026-11-07T12:00:00-05:00",
    "source_id": "fixture", "revision_id": "v1",
    "schema_version": "pit/1", "content_sha256": "a" * 64,
}


def test_late_import_cannot_affect_earlier_decision():
    with pytest.raises(ValueError, match="not locally known"):
        verify_observation_availability(
            BASE, decision_at="2026-11-05T16:00:00-05:00")


def test_later_revision_does_not_rewrite_earlier_view():
    old = BASE | {"ingested_at": "2026-11-04T10:00:00-05:00"}
    assert verify_observation_availability(
        old, decision_at="2026-11-05T16:00:00-05:00")["revision_id"] == "v1"
    newer = old | {"revision_id": "v2",
                   "ingested_at": "2026-11-07T12:00:00-05:00"}
    with pytest.raises(ValueError, match="not locally known"):
        verify_observation_availability(
            newer, decision_at="2026-11-05T16:00:00-05:00")


@pytest.mark.parametrize("field", [
    "event_time", "source_published_at", "first_available_at", "ingested_at",
])
def test_naive_timestamps_rejected(field):
    item = deepcopy(BASE)
    item[field] = "2026-11-04T12:00:00"
    with pytest.raises(ValueError):
        verify_observation_availability(
            item, decision_at="2026-11-08T12:00:00Z")


def test_stale_source_rejected():
    with pytest.raises(ValueError, match="stale"):
        verify_observation_availability(
            BASE, decision_at="2026-11-09T12:00:00Z",
            max_age_seconds=3600)


def test_publication_cannot_follow_first_availability():
    item = BASE | {"first_available_at": "2026-11-04T08:00:00-05:00"}
    with pytest.raises(ValueError, match="inconsistent"):
        verify_observation_availability(
            item, decision_at="2026-11-08T12:00:00Z")
