from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256

import pytest

from data_loader.source_vintage import (
    make_source_vintage,
    require_redistributable,
    select_asof_vintage,
    verify_source_use_receipt,
    verify_source_vintage,
)


def _hash(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _vintage(
    revision: str,
    *,
    available: str = "2026-01-02T08:00:00Z",
    ingested: str = "2026-01-02T09:00:00Z",
    attested: bool = True,
    observation_id: str = "SPY|2026-01-01",
    source_id: str = "vendor-a",
    license_id: str = "CC-BY-4.0",
    redistribution_allowed: bool = True,
):
    return make_source_vintage(
        source_id=source_id,
        source_version="vendor-api-v3",
        observation_id=observation_id,
        event_time="2026-01-01T21:00:00Z",
        source_published_at="2026-01-02T07:00:00Z",
        first_available_at=available,
        ingested_at=ingested,
        revision_id=revision,
        license_id=license_id,
        license_terms_sha256=_hash("license terms"),
        redistribution_allowed=redistribution_allowed,
        attribution_required=True,
        content_sha256=_hash(f"payload-{revision}"),
        vendor_first_available_attested=attested,
        availability_evidence_sha256=_hash(f"attestation-{revision}") if attested else None,
    )


def test_asof_selection_uses_latest_revision_available_at_cutoff():
    first = _vintage("rev-1")
    correction = _vintage(
        "rev-2",
        available="2026-01-04T08:00:00Z",
        ingested="2026-01-04T09:00:00Z",
    )

    before_correction = select_asof_vintage(
        [first, correction],
        observation_id="SPY|2026-01-01",
        decision_asof="2026-01-03T16:00:00Z",
    )
    after_correction = select_asof_vintage(
        [first, correction],
        observation_id="SPY|2026-01-01",
        decision_asof="2026-01-05T16:00:00Z",
    )

    assert before_correction.vintage.revision_id == "rev-1"
    assert after_correction.vintage.revision_id == "rev-2"
    assert before_correction.decision_asof == datetime(2026, 1, 3, 16, tzinfo=UTC)
    verify_source_use_receipt(before_correction)
    verify_source_use_receipt(after_correction)


def test_unattested_local_first_observed_time_requires_explicit_opt_in():
    local = _vintage("local-revision", attested=False)

    with pytest.raises(ValueError, match="verifiably available"):
        select_asof_vintage(
            [local],
            observation_id="SPY|2026-01-01",
            decision_asof="2026-01-03T16:00:00Z",
        )

    selected = select_asof_vintage(
        [local],
        observation_id="SPY|2026-01-01",
        decision_asof="2026-01-03T16:00:00Z",
        require_vendor_attestation=False,
        allow_local_first_observed=True,
    )
    assert selected.vintage.vendor_first_available_attested is False

    with pytest.raises(ValueError, match="verifiably available"):
        select_asof_vintage(
            [local],
            observation_id="SPY|2026-01-01",
            decision_asof="2026-01-02T08:30:00Z",
            require_vendor_attestation=False,
            allow_local_first_observed=True,
        )


def test_missing_first_available_timestamp_fails_closed():
    missing = make_source_vintage(
        source_id="vendor-a",
        source_version="v3",
        observation_id="SPY|2026-01-01",
        event_time="2026-01-01T21:00:00Z",
        source_published_at=None,
        first_available_at=None,
        ingested_at="2026-01-02T09:00:00Z",
        revision_id="unknown",
        license_id="unknown",
        license_terms_sha256=None,
        redistribution_allowed=False,
        attribution_required=False,
        content_sha256=_hash("payload"),
    )
    with pytest.raises(ValueError, match="verifiably available"):
        select_asof_vintage(
            [missing],
            observation_id="SPY|2026-01-01",
            decision_asof="2026-01-03T16:00:00Z",
            require_vendor_attestation=False,
            allow_local_first_observed=True,
        )


@pytest.mark.parametrize(
    ("published", "available", "ingested", "message"),
    [
        (
            "2025-12-31T00:00:00Z",
            "2026-01-02T08:00:00Z",
            "2026-01-02T09:00:00Z",
            "source publication precedes observation event time",
        ),
        (
            "2026-01-02T07:00:00Z",
            "2026-01-02T06:00:00Z",
            "2026-01-02T09:00:00Z",
            "first availability precedes source publication",
        ),
        (
            "2026-01-02T07:00:00Z",
            "2026-01-02T08:00:00Z",
            "2026-01-02T07:30:00Z",
            "local ingestion precedes first availability",
        ),
    ],
)
def test_contradictory_source_clocks_are_rejected(published, available, ingested, message):
    with pytest.raises(ValueError, match=message):
        make_source_vintage(
            source_id="vendor-a",
            source_version="v3",
            observation_id="SPY|2026-01-01",
            event_time="2026-01-01T21:00:00Z",
            source_published_at=published,
            first_available_at=available,
            ingested_at=ingested,
            revision_id="rev-1",
            license_id="CC-BY-4.0",
            license_terms_sha256=_hash("terms"),
            redistribution_allowed=True,
            attribution_required=True,
            content_sha256=_hash("payload"),
            vendor_first_available_attested=True,
            availability_evidence_sha256=_hash("attestation"),
        )


def test_receipt_hash_binds_revision_and_availability_evidence():
    vintage = _vintage("rev-1")
    verify_source_vintage(vintage)
    tampered = replace(vintage, revision_id="rev-2")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_source_vintage(tampered)


def test_ambiguous_latest_availability_is_rejected():
    left = _vintage("rev-left")
    right = _vintage("rev-right")
    with pytest.raises(ValueError, match="ambiguous"):
        select_asof_vintage(
            [left, right],
            observation_id="SPY|2026-01-01",
            decision_asof="2026-01-03T16:00:00Z",
        )


def test_source_license_is_enforced_before_redistribution():
    allowed = select_asof_vintage(
        [_vintage("rev-1")],
        observation_id="SPY|2026-01-01",
        decision_asof="2026-01-03T16:00:00Z",
    )
    require_redistributable(allowed)

    restricted = select_asof_vintage(
        [_vintage("rev-2", license_id="unknown", redistribution_allowed=False)],
        observation_id="SPY|2026-01-01",
        decision_asof="2026-01-03T16:00:00Z",
    )
    with pytest.raises(PermissionError, match="does not authorize redistribution"):
        require_redistributable(restricted)


def test_attested_first_available_requires_evidence_digest():
    with pytest.raises(ValueError, match="requires timestamp and evidence"):
        make_source_vintage(
            source_id="vendor-a",
            source_version="v3",
            observation_id="SPY|2026-01-01",
            event_time="2026-01-01T21:00:00Z",
            source_published_at="2026-01-02T07:00:00Z",
            first_available_at="2026-01-02T08:00:00Z",
            ingested_at="2026-01-02T09:00:00Z",
            revision_id="rev-1",
            license_id="CC-BY-4.0",
            license_terms_sha256=_hash("terms"),
            redistribution_allowed=True,
            attribution_required=True,
            content_sha256=_hash("payload"),
            vendor_first_available_attested=True,
        )


def test_provider_switch_requires_explicit_source_identity():
    vendor_a = _vintage("rev-1", source_id="vendor-a")
    vendor_b = _vintage(
        "rev-2",
        source_id="vendor-b",
        available="2026-01-03T08:00:00Z",
        ingested="2026-01-03T09:00:00Z",
    )
    with pytest.raises(ValueError, match="provider is ambiguous"):
        select_asof_vintage(
            [vendor_a, vendor_b],
            observation_id="SPY|2026-01-01",
            decision_asof="2026-01-04T16:00:00Z",
        )
    selected = select_asof_vintage(
        [vendor_a, vendor_b],
        observation_id="SPY|2026-01-01",
        source_id="vendor-a",
        decision_asof="2026-01-04T16:00:00Z",
    )
    assert selected.vintage.source_id == "vendor-a"


def test_revision_id_cannot_be_reused_for_different_content():
    first = _vintage("rev-1")
    conflicting = make_source_vintage(
        source_id="vendor-a",
        source_version="vendor-api-v3",
        observation_id="SPY|2026-01-01",
        event_time="2026-01-01T21:00:00Z",
        source_published_at="2026-01-02T07:00:00Z",
        first_available_at="2026-01-03T08:00:00Z",
        ingested_at="2026-01-03T09:00:00Z",
        revision_id="rev-1",
        license_id="CC-BY-4.0",
        license_terms_sha256=_hash("license terms"),
        redistribution_allowed=True,
        attribution_required=True,
        content_sha256=_hash("different-payload"),
        vendor_first_available_attested=True,
        availability_evidence_sha256=_hash("different-attestation"),
    )
    with pytest.raises(ValueError, match="revision identity"):
        select_asof_vintage(
            [first, conflicting],
            observation_id="SPY|2026-01-01",
            decision_asof="2026-01-04T16:00:00Z",
        )
