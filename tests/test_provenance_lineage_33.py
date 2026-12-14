"""Issue #33: provider-neutral provenance envelope and transformation lineage.

Deterministic and synthetic: no provider, network or clock dependency.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, timezone
from hashlib import sha256
from types import SimpleNamespace

import pytest

from data_loader.provenance_lineage import (
    SCHEMA_VERSION,
    Attestation,
    LineageError,
    ProvenanceEnvelope,
    SourceRef,
    ValidationStatus,
    canonical_sha256,
    summarize_lineage,
)
from data_loader.providers import DatasetDescriptor, SnapshotManifest
from data_loader.source_vintage import make_source_vintage, select_asof_vintage
from reflexive.platform.daily import _summarize_data_provenance


def _h(text: str) -> str:
    return sha256(text.encode()).hexdigest()


ASOF = "2026-12-10T21:00:00+00:00"


def _source(**overrides) -> SourceRef:
    fields = {
        "provider_id": "private-desk",
        "dataset_id": "eod-prices",
        "snapshot_id": "eod-2026-12-10",
        "content_sha256": _h("prices-v1"),
        "provider_revision": "abc123",
        "generated_at": "2026-12-10T20:30:00+00:00",
        "ingested_at": "2026-12-10T20:45:00+00:00",
        "ingestion_id": "ingest-1",
        "attestation": Attestation.VENDOR_ATTESTED,
        "license_id": "desk-internal-1",
    }
    fields.update(overrides)
    return SourceRef(**fields)


def _complete(source: SourceRef | None = None) -> ProvenanceEnvelope:
    env = ProvenanceEnvelope.from_sources(source or _source(), decision_asof=ASOF)
    env = env.then(
        "symbol-map",
        "1",
        _h("mapped"),
        performed_at="2026-12-10T20:50:00+00:00",
        params={"BRK.B": "BRK-B"},
    )
    env = env.then(
        "tz-normalize",
        "2",
        _h("utc"),
        performed_at="2026-12-10T20:51:00+00:00",
        params={"from": "America/New_York"},
    )
    env = env.with_semantics(
        instrument_map={"BRK-B": "BRK.B"},
        frequency="1d",
        timezone="America/New_York",
        calendar="XNYS",
    )
    return env.with_validation(
        ValidationStatus.PASSED, rules={"no_gaps": True}, results={"gaps": 0}
    )


# -- schema and completeness ---------------------------------------------------


def test_complete_envelope_has_no_problems_and_versioned_schema():
    env = _complete()
    assert env.schema_version == SCHEMA_VERSION
    assert env.completeness_problems() == []
    assert env.output_sha256 == _h("utc")
    env.verify_output(_h("utc"))


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda e: e.with_semantics(instrument_map={}), "instrument_map_missing"),
        (lambda e: e.with_semantics(frequency=""), "frequency_missing"),
        (lambda e: e.with_semantics(timezone=""), "timezone_missing"),
        (lambda e: e.with_semantics(calendar=""), "calendar_missing"),
        (
            lambda e: e.with_validation(
                "failed", rules={"no_gaps": True}, results={"gaps": 3}
            ),
            "validation_failed",
        ),
        (
            lambda e: e.model_copy(update={"decision_asof": None}).revalidate(),
            "decision_asof_missing",
        ),
    ],
)
def test_missing_metadata_blocks_complete_provenance(change, problem):
    env = change(_complete())
    assert problem in env.completeness_problems()
    assert summarize_lineage(env.model_dump(mode="json"))["complete"] is False


def test_unvalidated_and_uningested_sources_are_incomplete():
    env = ProvenanceEnvelope.from_sources(_source(ingested_at=None))
    problems = env.completeness_problems()
    assert "validation_not_run" in problems
    assert any(
        p.startswith("ingestion_time_missing:private-desk/eod-prices") for p in problems
    )


@pytest.mark.parametrize(
    "attestation", [Attestation.SYNTHETIC, Attestation.LOCAL_FIRST_OBSERVED]
)
def test_synthetic_and_local_sources_never_count_as_vendor_attested(attestation):
    env = _complete(_source(attestation=attestation))
    assert any(
        p.startswith("not_vendor_attested:") for p in env.completeness_problems()
    )
    assert env.public_summary()["sources"][0]["attestation"] == attestation.value


def test_redistribution_needs_known_license():
    with pytest.raises(ValueError, match="known license_id"):
        _source(redistribution_allowed=True, license_id="unknown")
    assert _complete().redistributable is False
    assert _complete(_source(redistribution_allowed=True)).redistributable is True


# -- timestamps ----------------------------------------------------------------


def test_naive_timestamp_rejected_and_offsets_normalised_to_utc():
    with pytest.raises(ValueError, match="explicit UTC offset"):
        _source(generated_at=datetime(2026, 12, 10, 20, 30))  # noqa: DTZ001
    ny = timezone(timedelta(hours=-5))
    src = _source(generated_at=datetime(2026, 12, 10, 15, 30, tzinfo=ny))
    assert src.generated_at == datetime(2026, 12, 10, 20, 30, tzinfo=UTC)
    assert src.digest == _source().digest


def test_timezone_mismatch_shifting_a_source_past_the_cutoff_is_rejected():
    # 20:30 New York is 01:30 UTC the next day: after the 21:00 UTC cutoff.
    ny = timezone(timedelta(hours=-5))
    late = _source(
        generated_at=datetime(2026, 12, 10, 20, 30, tzinfo=ny),
        ingested_at=datetime(2026, 12, 10, 20, 45, tzinfo=ny),
    )
    with pytest.raises(ValueError, match="generated after the decision cutoff"):
        ProvenanceEnvelope.from_sources(late, decision_asof=ASOF)


def test_ingestion_after_cutoff_is_rejected_even_when_vendor_was_earlier():
    late = _source(ingested_at="2026-12-10T21:05:00+00:00")
    with pytest.raises(ValueError, match="ingested after the decision cutoff"):
        ProvenanceEnvelope.from_sources(late, decision_asof=ASOF)


def test_ingestion_cannot_precede_generation():
    with pytest.raises(ValueError, match="before it was generated"):
        _source(ingested_at="2026-12-10T20:00:00+00:00")


# -- late revisions --------------------------------------------------------------


def test_late_revision_is_a_new_source_with_a_new_lineage_digest():
    original = _complete()
    revised = _complete(
        _source(
            snapshot_id="eod-2026-12-10-r2",
            content_sha256=_h("prices-v2"),
            generated_at="2026-12-10T20:40:00+00:00",
            ingested_at="2026-12-10T20:46:00+00:00",
        )
    )
    assert revised.lineage_sha256 != original.lineage_sha256
    # The original lineage still names only the original snapshot.
    assert [s.snapshot_id for s in original.trace(original.output_sha256)] == [
        "eod-2026-12-10"
    ]


def test_late_revision_after_cutoff_cannot_enter_an_earlier_decision():
    late = _source(
        snapshot_id="eod-2026-12-10-r3",
        content_sha256=_h("prices-v3"),
        generated_at="2026-12-11T08:00:00+00:00",
        ingested_at="2026-12-11T08:05:00+00:00",
    )
    with pytest.raises(ValueError, match="after the decision cutoff"):
        ProvenanceEnvelope.from_sources(_source(), late, decision_asof=ASOF)


# -- lineage ---------------------------------------------------------------------


def test_symbol_remapping_and_adjustment_preserve_lineage_to_every_source():
    prices = _source()
    actions = _source(
        dataset_id="corporate-actions",
        snapshot_id="ca-2026-12-10",
        content_sha256=_h("splits"),
    )
    env = ProvenanceEnvelope.from_sources(prices, actions, decision_asof=ASOF)
    env = env.then(
        "symbol-map",
        "1",
        _h("mapped"),
        performed_at="2026-12-10T20:50:00+00:00",
        parents=(prices.digest,),
    )
    env = env.then(
        "corporate-action-adjust",
        "3",
        _h("adjusted"),
        performed_at="2026-12-10T20:52:00+00:00",
        parents=(_h("mapped"), actions.digest),
    )
    assert [s.dataset_id for s in env.trace(env.output_sha256)] == [
        "corporate-actions",
        "eod-prices",
    ]
    assert [s.dataset_id for s in env.trace(_h("mapped"))] == ["eod-prices"]
    assert env.public_summary()["transforms"] == [
        "symbol-map@1",
        "corporate-action-adjust@3",
    ]


def test_step_with_unknown_parent_is_rejected():
    with pytest.raises(ValueError, match="neither a source nor an earlier output"):
        ProvenanceEnvelope.from_sources(_source()).then(
            "x", "1", _h("out"), performed_at=ASOF, parents=(_h("forged"),)
        )


def test_steps_must_run_in_order_and_outputs_cannot_repeat():
    env = ProvenanceEnvelope.from_sources(_source()).then(
        "a", "1", _h("a"), performed_at="2026-12-10T20:50:00+00:00"
    )
    with pytest.raises(ValueError, match="before its predecessor"):
        env.then("b", "1", _h("b"), performed_at="2026-12-10T20:49:00+00:00")
    with pytest.raises(ValueError, match="reuses an existing digest"):
        env.then("b", "1", _h("a"), performed_at="2026-12-10T20:51:00+00:00")


def test_output_digest_must_match_end_of_lineage():
    env = _complete()
    with pytest.raises(LineageError, match="does not match"):
        env.verify_output(_h("mapped"))
    with pytest.raises(LineageError, match="not part of this lineage"):
        env.trace(_h("elsewhere"))


# -- tampering -------------------------------------------------------------------


def test_tampered_source_breaks_the_chain():
    raw = _complete().model_dump(mode="json")
    raw["sources"][0]["content_sha256"] = _h("swapped")
    with pytest.raises(ValueError, match="neither a source nor an earlier output"):
        ProvenanceEnvelope.model_validate(raw)
    assert summarize_lineage(raw) == {"verified": False}


def test_any_edit_changes_the_lineage_digest():
    env = _complete()
    raw = env.model_dump(mode="json")
    raw["steps"][1]["transform_version"] = "3"
    assert ProvenanceEnvelope.model_validate(raw).lineage_sha256 != env.lineage_sha256


def test_unknown_schema_and_extra_fields_rejected():
    raw = _complete().model_dump(mode="json")
    with pytest.raises(ValueError, match="unsupported provenance schema"):
        ProvenanceEnvelope.model_validate(
            {**raw, "schema_version": "rfa/provenance-envelope/0"}
        )
    with pytest.raises(ValueError):
        ProvenanceEnvelope.model_validate({**raw, "raw_payload": "secret"})


def test_round_trip_and_digest_are_deterministic():
    a, b = _complete(), _complete()
    assert a.lineage_sha256 == b.lineage_sha256
    body = json.dumps(a.model_dump(mode="json"))
    assert ProvenanceEnvelope.model_validate(json.loads(body)) == a
    assert canonical_sha256({"b": 1, "a": 2}) == canonical_sha256({"a": 2, "b": 1})


# -- adapters from existing receipts ---------------------------------------------


def test_from_provider_snapshot_carries_license_and_knowledge_time():
    descriptor = DatasetDescriptor(
        provider_id="private-desk",
        dataset_id="flows",
        record_kind="observation",
        record_schema_version=1,
        title="Private flow index",
        license_id="desk-internal-1",
        visibility="public",
        redistribution_allowed=True,
    )
    manifest = SnapshotManifest(
        provider_id="private-desk",
        dataset_id="flows",
        snapshot_id="flows-1",
        generated_at="2026-12-10T07:00:00+00:00",
        status="complete",
        record_count=1,
        content_sha256=_h("flows"),
        source_revision="deadbeef",
    )
    snap = SimpleNamespace(descriptor=descriptor, manifest=manifest)
    src = SourceRef.from_snapshot(
        snap,
        attestation=Attestation.VENDOR_ATTESTED,
        ingested_at="2026-12-10T07:05:00+00:00",
    )
    assert (src.snapshot_id, src.provider_revision, src.license_id) == (
        "flows-1",
        "deadbeef",
        "desk-internal-1",
    )
    assert src.redistribution_allowed is True
    assert src.generated_at == datetime(2026, 12, 10, 7, tzinfo=UTC)


@pytest.mark.parametrize(
    ("attested", "expected"),
    [(True, Attestation.VENDOR_ATTESTED), (False, Attestation.LOCAL_FIRST_OBSERVED)],
)
def test_from_source_use_receipt_keeps_attestation_distinct(attested, expected):
    vintage = make_source_vintage(
        source_id="vendor-a",
        source_version="api-v3",
        observation_id="SPY|2026-12-09",
        event_time="2026-12-09T21:00:00Z",
        source_published_at="2026-12-10T07:00:00Z",
        first_available_at="2026-12-10T07:00:00Z" if attested else None,
        ingested_at="2026-12-10T08:00:00Z",
        revision_id="r1",
        license_id="vendor-a-eod",
        license_terms_sha256=_h("terms"),
        redistribution_allowed=False,
        attribution_required=True,
        content_sha256=_h("spy"),
        vendor_first_available_attested=attested,
        availability_evidence_sha256=_h("evidence") if attested else None,
    )
    use = select_asof_vintage(
        [vintage],
        observation_id="SPY|2026-12-09",
        decision_asof=ASOF,
        require_vendor_attestation=attested,
        allow_local_first_observed=not attested,
    )
    src = SourceRef.from_source_use_receipt(use, dataset_id="eod-prices")
    assert src.attestation is expected
    assert src.ingested_at == datetime(2026, 12, 10, 8, tzinfo=UTC)
    assert src.ingestion_id == vintage.source_receipt_sha256
    ProvenanceEnvelope.from_sources(src, decision_asof=ASOF)


# -- reports ---------------------------------------------------------------------


def test_public_summary_is_bounded_and_leaks_no_params_or_symbols():
    summary = _complete().public_summary()
    text = json.dumps(summary)
    for secret in ("BRK.B", "America/New_York", "ingest-1", "abc123", "no_gaps"):
        assert secret not in text
    assert set(summary) == {
        "schema",
        "lineage_sha256",
        "output_sha256",
        "decision_asof",
        "sources",
        "transforms",
        "validation",
        "complete",
        "redistributable",
    }


def test_daily_summary_reverifies_lineage_carried_on_market_state():
    env = _complete()
    good = _summarize_data_provenance({"lineage": env.model_dump(mode="json")})
    assert good["lineage"]["verified"] is True
    assert good["lineage"]["lineage_sha256"] == env.lineage_sha256
    assert good["lineage"]["complete"] is True

    raw = env.model_dump(mode="json")
    raw["steps"][0]["parents"] = [_h("forged")]
    assert _summarize_data_provenance({"lineage": raw})["lineage"] == {
        "verified": False
    }
    assert _summarize_data_provenance({})["lineage"] is None
