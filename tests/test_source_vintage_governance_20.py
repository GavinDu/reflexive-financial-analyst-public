from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256

import pandas as pd
import pytest

from data_loader.macro_vintages import (
    align_macro_vintages_to_daily,
    make_synthetic_macro_vintage_records,
)
from data_loader.source_vintage import (
    _digest,
    _vintage_payload,
    make_source_vintage,
    make_synthetic_price_vintage_records,
    require_redistributable,
    select_asof_vintage,
    source_use_receipt_from_record,
    source_use_receipt_to_record,
    validate_price_vintage_panel,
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


def test_vendor_attestation_does_not_bypass_rfa_ingestion_cutoff():
    vintage = _vintage(
        "vendor-rev-not-yet-ingested",
        available="2026-01-02T08:00:00Z",
        ingested="2026-01-02T09:00:00Z",
    )
    with pytest.raises(ValueError, match="verifiably available"):
        select_asof_vintage(
            [vintage],
            observation_id="SPY|2026-01-01",
            decision_asof="2026-01-02T08:30:00Z",
        )

    selected = select_asof_vintage(
        [vintage],
        observation_id="SPY|2026-01-01",
        decision_asof="2026-01-02T09:30:00Z",
    )
    earlier_cutoff = datetime(2026, 1, 2, 8, 30, tzinfo=UTC)
    forged = replace(
        selected,
        decision_asof=earlier_cutoff,
        use_receipt_sha256=_digest(
            {
                "schema": "rfa/source-vintage-use/1",
                "source_receipt_sha256": vintage.source_receipt_sha256,
                "decision_asof": earlier_cutoff.isoformat(),
                "availability_basis": "vendor_attested",
            }
        ),
    )
    with pytest.raises(ValueError, match="outside its decision-time availability"):
        verify_source_use_receipt(forged)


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


def test_duplicate_source_receipt_is_rejected():
    vintage = _vintage("duplicate-receipt")
    with pytest.raises(ValueError, match="ambiguous"):
        select_asof_vintage(
            [vintage, vintage],
            observation_id="SPY|2026-01-01",
            decision_asof="2026-01-03T16:00:00Z",
        )


def test_source_license_is_enforced_before_redistribution():
    allowed = select_asof_vintage(
        [_vintage("rev-1")],
        observation_id="SPY|2026-01-01",
        decision_asof="2026-01-03T16:00:00Z",
    )
    with pytest.raises(PermissionError, match="requires attribution"):
        require_redistributable(allowed)
    require_redistributable(allowed, attribution_provided=True)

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
    with pytest.raises(ValueError, match="provider is ambiguous"):
        select_asof_vintage(
            [vendor_a, vendor_b],
            observation_id="SPY|2026-01-01",
            decision_asof="2026-01-02T12:00:00Z",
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


def test_synthetic_macro_alignment_uses_local_availability_without_vendor_attestation():
    import pandas as pd

    from data_loader.macro_vintages import (
        align_macro_vintages_to_daily,
        make_synthetic_macro_vintage_records,
    )

    macro = pd.DataFrame(
        {"NFCI": [0.1, 0.2]},
        index=pd.to_datetime(["2026-01-31", "2026-02-01"]),
    )
    records = make_synthetic_macro_vintage_records(macro)
    decision_index = macro.index + pd.Timedelta(days=1)
    aligned = align_macro_vintages_to_daily(
        records,
        macro.index,
        decision_asof_index=decision_index,
        allow_unattested_synthetic=True,
    )
    assert aligned["NFCI"].tolist() == [0.1, 0.2]
    assert aligned.attrs["vendor_vintages_attested"] is False
    assert aligned.attrs["availability_policy"] == "synthetic_local_first_observed"


def test_macro_vintage_is_not_visible_until_rfa_ingests_it():
    import pandas as pd

    from data_loader.macro_vintages import (
        align_macro_vintages_to_daily,
        make_synthetic_macro_vintage_records,
    )

    macro = pd.DataFrame(
        {"NFCI": [0.1]},
        index=pd.to_datetime(["2026-01-01T00:00:00Z"], utc=True),
    )
    records = make_synthetic_macro_vintage_records(macro)
    record = records[0]
    record["vendor_first_available_attested"] = True
    record["availability_evidence_sha256"] = _hash("vendor availability evidence")
    record["ingested_at"] = (
        pd.Timestamp(record["first_available_at"]) + pd.Timedelta(hours=1)
    )
    decision_index = pd.to_datetime(
        ["2026-01-01T00:40:00Z", "2026-01-01T02:00:00Z"], utc=True
    )
    aligned = align_macro_vintages_to_daily(
        records,
        decision_index,
        decision_asof_index=decision_index,
    )
    assert pd.isna(aligned.iloc[0]["NFCI"])
    assert aligned.iloc[1]["NFCI"] == pytest.approx(0.1)


def test_provider_panel_receipt_records_unknown_availability_and_license():
    from data_loader.market import (
        _local_provider_receipt,
        require_provider_panel_redistributable,
        verify_local_provider_receipt,
    )

    receipt = _local_provider_receipt(
        "yfinance",
        "1.2.3",
        "SPY",
        {"close": [100.0, 101.0]},
        "provider_session_date_timezone_unresolved",
    )
    assert receipt["source_id"] == "yfinance"
    assert receipt["source_version"] == "1.2.3"
    assert receipt["first_available_at"] is None
    assert receipt["vendor_first_available_attested"] is False
    assert receipt["license_id"] == "unknown"
    assert receipt["redistribution_allowed"] is False
    assert len(receipt["content_sha256"]) == 64
    assert len(receipt["receipt_sha256"]) == 64
    verify_local_provider_receipt(receipt)
    with pytest.raises(PermissionError, match="does not authorize redistribution"):
        require_provider_panel_redistributable(receipt)
    tampered = {**receipt, "license_id": "CC0"}
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_local_provider_receipt(tampered)


def test_local_first_observed_orders_revisions_by_ingestion_not_fetch_timestamp():
    earlier_ingest = _vintage(
        "local-rev-1",
        available="2026-01-02T08:00:00Z",
        ingested="2026-01-02T10:30:00Z",
        attested=False,
    )
    later_fetch_but_earlier_ingest = _vintage(
        "local-rev-2",
        available="2026-01-02T09:00:00Z",
        ingested="2026-01-02T09:30:00Z",
        attested=False,
    )
    selected = select_asof_vintage(
        [earlier_ingest, later_fetch_but_earlier_ingest],
        observation_id="SPY|2026-01-01",
        decision_asof="2026-01-02T11:00:00Z",
        require_vendor_attestation=False,
        allow_local_first_observed=True,
    )
    assert selected.vintage.revision_id == "local-rev-1"
    assert selected.availability_basis == "local_first_observed"
    verify_source_use_receipt(selected)


def test_local_first_observed_does_not_require_vendor_publication_or_availability_clock():
    vintage = make_source_vintage(
        source_id="local-import",
        source_version="local-import-v1",
        observation_id="SPY|2026-01-01",
        event_time="2026-01-01T21:00:00Z",
        source_published_at=None,
        first_available_at=None,
        ingested_at="2026-01-02T09:00:00Z",
        revision_id="local-rev-1",
        license_id="unknown",
        license_terms_sha256=None,
        redistribution_allowed=False,
        attribution_required=True,
        content_sha256=_hash("local payload"),
    )
    selected = select_asof_vintage(
        [vintage],
        observation_id="SPY|2026-01-01",
        decision_asof="2026-01-02T09:30:00Z",
        require_vendor_attestation=False,
        allow_local_first_observed=True,
    )
    assert selected.vintage.first_available_at is None
    assert selected.vintage.source_published_at is None
    assert selected.availability_basis == "local_first_observed"
    verify_source_use_receipt(selected)


def test_source_use_receipt_record_round_trips_and_rejects_tampering():
    receipt = select_asof_vintage(
        [_vintage("durable-receipt")],
        observation_id="SPY|2026-01-01",
        decision_asof="2026-01-03T16:00:00Z",
    )
    record = source_use_receipt_to_record(receipt)
    restored = source_use_receipt_from_record(record)
    assert restored == receipt

    tampered = {
        **record,
        "vintage": {
            **record["vintage"],
            "availability_evidence_sha256": _hash("different evidence"),
        },
    }
    with pytest.raises(ValueError, match="checksum mismatch"):
        source_use_receipt_from_record(tampered)


def test_rehydrated_vendor_use_receipt_rejects_unknown_version_or_revision():
    cutoff = datetime(2026, 1, 3, tzinfo=UTC)
    for source_version, revision_id in (
        ("unknown", "vendor-r1"),
        ("vendor-api-v3", "unversioned"),
    ):
        vintage = make_source_vintage(
            source_id="vendor-a",
            source_version=source_version,
            observation_id="SPY|2026-01-01",
            event_time="2026-01-01T21:00:00Z",
            source_published_at="2026-01-02T07:00:00Z",
            first_available_at="2026-01-02T08:00:00Z",
            ingested_at="2026-01-02T09:00:00Z",
            revision_id=revision_id,
            license_id="CC-BY-4.0",
            license_terms_sha256=_hash("terms"),
            redistribution_allowed=True,
            attribution_required=False,
            content_sha256=_hash("content"),
            vendor_first_available_attested=True,
            availability_evidence_sha256=_hash("availability-evidence"),
        )
        vintage_record = _vintage_payload(vintage)
        vintage_record["source_receipt_sha256"] = vintage.source_receipt_sha256
        basis = "vendor_attested"
        use_hash = _digest(
            {
                "schema": "rfa/source-vintage-use/1",
                "source_receipt_sha256": vintage.source_receipt_sha256,
                "decision_asof": cutoff.isoformat(),
                "availability_basis": basis,
            }
        )
        record = {
            "schema": "rfa/source-use-receipt-record/1",
            "vintage": vintage_record,
            "decision_asof": cutoff.isoformat(),
            "availability_basis": basis,
            "use_receipt_sha256": use_hash,
        }
        with pytest.raises(ValueError, match="known source version, revision"):
            source_use_receipt_from_record(record)


@pytest.mark.parametrize("missing_index", ["price", "decision"])
def test_macro_alignment_rejects_missing_index_timestamps(missing_index):
    macro = pd.DataFrame(
        {"NFCI": [0.1]},
        index=pd.DatetimeIndex(["2026-01-31T00:00:00Z"]),
    )
    records = make_synthetic_macro_vintage_records(macro)
    price_index = (
        pd.DatetimeIndex([pd.NaT], tz="UTC")
        if missing_index == "price"
        else macro.index
    )
    decision_index = (
        pd.DatetimeIndex([pd.NaT], tz="UTC")
        if missing_index == "decision"
        else macro.index
    )
    expected = "price index" if missing_index == "price" else "decision-as-of index"
    with pytest.raises(ValueError, match=expected):
        align_macro_vintages_to_daily(
            records,
            price_index,
            decision_asof_index=decision_index,
            allow_unattested_synthetic=True,
        )


def test_price_vintage_observation_identity_binds_instrument_and_event_time():
    close = pd.DataFrame(
        {"SPY": [100.0]},
        index=pd.DatetimeIndex(["2026-01-01T21:00:00Z"]),
    )
    records = make_synthetic_price_vintage_records(close)
    records[0]["instrument"] = "QQQ"
    with pytest.raises(ValueError, match="observation identity"):
        validate_price_vintage_panel(
            close,
            records,
            decision_asof_index=pd.DatetimeIndex(["2026-01-02T00:00:00Z"]),
            allow_unattested_synthetic=True,
        )


def test_macro_vintage_observation_identity_binds_series_and_event_time():
    macro = pd.DataFrame(
        {"NFCI": [0.1]},
        index=pd.DatetimeIndex(["2026-01-31T00:00:00Z"]),
    )
    records = make_synthetic_macro_vintage_records(macro)
    records[0]["observation_id"] = "OTHER|2026-01-31T00:00:00+00:00"
    with pytest.raises(ValueError, match="observation identity"):
        align_macro_vintages_to_daily(
            records,
            macro.index,
            decision_asof_index=macro.index + pd.Timedelta(days=1),
            allow_unattested_synthetic=True,
        )


def test_macro_vintage_alignment_returns_float_columns():
    source_index = pd.date_range("2026-01-01", periods=3, freq="MS")
    macro = pd.DataFrame({"CPIAUCSL": [100.0, 101.0, 102.0]}, index=source_index)
    vintages = make_synthetic_macro_vintage_records(macro)
    decisions = pd.date_range(
        pd.Timestamp.now(tz="UTC").normalize() + pd.Timedelta(days=2),
        periods=3,
        freq="B",
    )

    aligned = align_macro_vintages_to_daily(
        vintages,
        decisions,
        decision_asof_index=decisions,
        allow_unattested_synthetic=True,
    )

    assert pd.api.types.is_float_dtype(aligned["CPIAUCSL"].dtype)
    assert aligned["CPIAUCSL"].notna().any()
