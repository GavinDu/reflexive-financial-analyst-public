"""Issue #15 — independent source-stamped ETF and BTC venue clock checks.

These synthetic fixtures do NOT certify vendor or exchange calendar truth.
"""

from __future__ import annotations

from datetime import datetime
from hashlib import sha256

import pytest

from data_loader.market_calendar import ObservedClose, VenueCalendar


def fixture() -> dict:
    return {
        "schema": "rfa/venue-calendar/1",
        "source": "synthetic_test_only_not_exchange_attested",
        "version": "2026.11.13-test-v1",
        "recorded_at": "2026-01-01T00:00:00Z",
        "instruments": {
            "SPY": "XNYS",
            "VOO": "XNYS",
            "TLT": "XNYS",
            "UUP": "XNYS",
            "GLD": "XNYS",
            "BTC-USD": "CRYPTO_UTC",
        },
        "sessions": [
            {
                "venue": "XNYS",
                "date": "2026-03-06",
                "status": "open",
                "recorded_at": "2026-01-02T00:00:00Z",
                "timezone": "America/New_York",
                "opens_local": "09:30",
                "closes_local": "16:00",
            },
            {
                "venue": "XNYS",
                "date": "2026-03-09",
                "status": "open",
                "recorded_at": "2026-01-02T00:00:00Z",
                "timezone": "America/New_York",
                "opens_local": "09:30",
                "closes_local": "16:00",
            },
            {
                "venue": "XNYS",
                "date": "2026-11-26",
                "status": "closed",
                "recorded_at": "2026-01-02T00:00:00Z",
            },
            {
                "venue": "XNYS",
                "date": "2026-11-27",
                "status": "open",
                "recorded_at": "2026-01-02T00:00:00Z",
                "timezone": "America/New_York",
                "opens_local": "09:30",
                "closes_local": "13:00",
            },
            {
                "venue": "XNYS",
                "date": "2026-11-30",
                "status": "open",
                "recorded_at": "2026-01-02T00:00:00Z",
                "timezone": "America/New_York",
                "opens_local": "09:30",
                "closes_local": "16:00",
            },
        ],
    }


def observed(
    session: str, timestamp: str, available: str, price: float = 110.0
) -> ObservedClose:
    return ObservedClose(
        "SPY",
        session,
        timestamp,
        None,
        price,
        "fixture-v1",
        ingested_at=available,
        content_sha256=sha256(
            f"SPY|{session}|{timestamp}|{price}".encode()
        ).hexdigest(),
    )


def test_next_etf_clock_correct_across_dst_and_thanksgiving_half_day():
    cal = VenueCalendar(fixture())
    day, close = cal.next_scheduled_close("SPY", "2026-03-06T21:00:00Z")
    assert day.isoformat() == "2026-03-09"
    assert close.isoformat() == "2026-03-09T20:00:00+00:00"
    assert cal.close_at(
        "2026-03-06", venue="XNYS", decision_asof="2026-03-06T21:00:00Z"
    ).isoformat() == ("2026-03-06T21:00:00+00:00")
    assert cal.close_at(
        "2026-11-27", venue="XNYS", decision_asof="2026-11-27T18:00:00Z"
    ).isoformat() == ("2026-11-27T18:00:00+00:00")
    day, close = cal.next_scheduled_close("SPY", "2026-11-27T18:00:00Z")
    assert day.isoformat() == "2026-11-30"
    assert close.isoformat() == "2026-11-30T21:00:00+00:00"


def test_nominal_crypto_utc_weekend_clock_is_not_exchange_execution_proof():
    cal = VenueCalendar(fixture())
    day, close = cal.next_scheduled_close("BTC-USD", "2026-11-28T15:00:00Z")
    assert day.isoformat() == "2026-11-28"
    assert close.isoformat() == "2026-11-29T00:00:00+00:00"
    with pytest.raises(ValueError, match="unknown instrument"):
        cal.next_scheduled_close("ETH-USD", "2026-11-28T15:00:00Z")


def test_missing_holiday_weekday_and_unrecorded_revision_fail_closed():
    raw = fixture()
    raw["sessions"] = [r for r in raw["sessions"] if r["date"] != "2026-11-26"]
    with pytest.raises(ValueError, match="unrecorded weekday"):
        VenueCalendar(raw).next_scheduled_close("SPY", "2026-11-25T22:00:00Z")
    raw = fixture()
    raw["sessions"][-1]["recorded_at"] = "2026-12-02T00:00:00Z"
    with pytest.raises(ValueError, match="not known"):
        VenueCalendar(raw).next_scheduled_close("SPY", "2026-11-27T18:00:00Z")


def test_no_observed_price_is_fabricated_from_schedule():
    cal = VenueCalendar(fixture())
    signal = "2026-11-27T18:00:00Z"
    with pytest.raises(ValueError, match="missing or duplicate"):
        cal.next_observed_close("SPY", signal, [], asof="2026-12-01T01:00:00Z")
    b = observed("2026-11-30", "2026-11-30T21:00:00Z", "2026-11-30T21:01:00Z")
    assert b.first_available_at is None
    with pytest.raises(ValueError, match="not yet available"):
        cal.next_observed_close("SPY", signal, [b], asof="2026-11-30T21:00:30Z")
    assert cal.next_observed_close(
        "SPY",
        signal,
        [b],
        asof="2026-12-01T00:00:00Z",
        require_vendor_attestation=False,
    ) == b
    with pytest.raises(ValueError, match="duplicate"):
        cal.next_observed_close("SPY", signal, [b, b], asof="2026-12-01T00:00:00Z")


@pytest.mark.parametrize("price", [0, -3, float("nan"), float("inf"), True])
def test_invalid_source_price_is_rejected(price):
    cal = VenueCalendar(fixture())
    b = observed("2026-11-30", "2026-11-30T21:00:00Z", "2026-11-30T21:01:00Z", price)
    with pytest.raises(ValueError, match="price/provenance"):
        cal.next_observed_close(
            "SPY", "2026-11-27T18:00:00Z", [b], asof="2026-12-01T00:00:00Z"
        )


def test_wrong_event_clock_or_negative_source_latency_rejected():
    cal = VenueCalendar(fixture())
    late = observed("2026-11-30", "2026-11-30T20:00:00Z", "2026-11-30T21:10:00Z")
    with pytest.raises(ValueError, match="event clock"):
        cal.next_observed_close(
            "SPY", "2026-11-27T18:00:00Z", [late], asof="2026-12-01T00:00:00Z"
        )
    with pytest.raises(ValueError, match="local ingestion precedes its bar event"):
        observed("2026-11-30", "2026-11-30T21:00:00Z", "2026-11-30T20:59:59Z")


def test_source_manifest_is_not_modified_by_external_mutations():
    raw = fixture()
    cal = VenueCalendar(raw)
    digest = cal.source_sha256
    raw["sessions"][0]["closes_local"] = "11:00"
    raw["instruments"]["SPY"] = "CRYPTO_UTC"
    assert cal.source_sha256 == digest
    assert cal.venue_for("SPY") == "XNYS"
    assert (
        cal.close_at(
            "2026-03-06", venue="XNYS", decision_asof="2026-03-06T21:00:00Z"
        ).hour
        == 21
    )


def test_ambiguous_dst_local_clock_and_naive_asof_rejected():
    raw = fixture()
    raw["sessions"][0].update(
        date="2026-11-01", opens_local="01:30", closes_local="02:30"
    )
    with pytest.raises(ValueError, match="ambiguous venue local clock"):
        VenueCalendar(raw)
    cal = VenueCalendar(fixture())
    with pytest.raises(ValueError, match="timezone-aware"):
        cal.next_scheduled_close("SPY", datetime(2026, 11, 27, 18))


def test_closed_and_unknown_session_cannot_offer_a_default_1600_close():
    cal = VenueCalendar(fixture())
    with pytest.raises(ValueError, match="market closed"):
        cal.close_at("2026-11-26", venue="XNYS", decision_asof="2026-11-27T00:00:00Z")
    with pytest.raises(ValueError, match="missing venue session"):
        cal.close_at("2026-12-01", venue="XNYS", decision_asof="2026-12-02T00:00:00Z")


def test_unsupported_venue_is_not_authorized_by_forged_schedule_rows():
    raw = fixture()
    raw["instruments"]["SPY"] = "MARS"
    raw["sessions"].append(
        {
            "venue": "MARS",
            "date": "2026-11-30",
            "status": "open",
            "recorded_at": "2026-01-02T00:00:00Z",
            "timezone": "America/New_York",
            "opens_local": "09:30",
            "closes_local": "16:00",
        }
    )
    with pytest.raises(ValueError, match="unsupported venue calendar"):
        VenueCalendar(raw)


def test_observed_close_requires_vendor_vintage_attestation_by_default():
    from hashlib import sha256

    cal = VenueCalendar(fixture())
    b = observed("2026-11-30", "2026-11-30T21:00:00Z", "2026-11-30T21:01:00Z")
    with pytest.raises(ValueError, match="lacks vendor first-availability attestation"):
        cal.next_observed_close(
            "SPY", "2026-11-27T18:00:00Z", [b], asof="2026-12-01T00:00:00Z"
        )

    attested = ObservedClose(
        "SPY",
        "2026-11-30",
        "2026-11-30T21:00:00Z",
        "2026-11-30T21:01:00Z",
        110.0,
        "vendor-feed",
        source_version="feed-v2",
        source_published_at="2026-11-30T21:00:00Z",
        ingested_at="2026-11-30T21:02:00Z",
        revision_id="revision-4",
        license_id="vendor-licensed",
        license_terms_sha256=sha256(b"vendor terms").hexdigest(),
        redistribution_allowed=False,
        attribution_required=True,
        content_sha256=sha256(b"SPY close 110").hexdigest(),
        vendor_first_available_attested=True,
        availability_evidence_sha256=sha256(b"availability proof").hexdigest(),
    )
    result = cal.next_observed_close(
        "SPY", "2026-11-27T18:00:00Z", [attested], asof="2026-12-01T00:00:00Z"
    )
    assert result.to_source_vintage().revision_id == "revision-4"
