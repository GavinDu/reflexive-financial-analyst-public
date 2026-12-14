"""Issue #33: provenance envelopes carried into market state, run artifacts and receipts.

Synthetic panels only; no provider, network or broker.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from data_loader.provenance_lineage import (
    Attestation,
    ProvenanceEnvelope,
    ValidationStatus,
    check_sources_from_uses,
    sources_from_uses,
    summarize_lineage,
)
from reflexive.core.state import build_state_from_frames, make_synthetic_bars
from reflexive.platform.daily import (
    _lineage_record,
    _summarize_data_provenance,
)
from reflexive.research.local_replay import (
    ReplayError,
    create_local_manifest,
    replay_local_manifest,
)


@pytest.fixture(scope="module")
def panels():
    return make_synthetic_bars(years=1, seed=5, asof="2026-12-10")


@pytest.fixture(scope="module")
def state(panels):
    return build_state_from_frames(panels["close"], panels["volume"], panels["ohlc"],
                                   panels["macro"], require_point_in_time=True)


def _uses(state):
    return {
        "prices": _rehydrate(state.data_provenance["price_source_use_receipt_records"]),
        "macro": _rehydrate(state.data_provenance["macro_source_use_receipt_records"]),
    }


def _rehydrate(records):
    from data_loader.source_vintage import source_use_receipt_from_record

    return [source_use_receipt_from_record(r) for r in records]


# -- market state ----------------------------------------------------------------


def test_state_carries_a_verified_envelope_bound_to_its_receipts(state):
    prov = state.data_provenance
    assert prov["lineage_error"] is None
    env = ProvenanceEnvelope.model_validate(prov["lineage"])
    assert {s.dataset_id for s in env.sources} == {"prices", "macro"}
    assert [f"{s.transform_id}@{s.transform_version}" for s in env.steps] == [
        "build-market-state@1"]
    assert env.validation.status is ValidationStatus.PASSED
    assert set(env.semantics.instrument_map) == {str(c) for c in state.close.columns}
    # Synthetic receipts stay local-first-observed, so provenance is incomplete.
    assert all(s.attestation is Attestation.LOCAL_FIRST_OBSERVED for s in env.sources)
    problems = env.completeness_problems()
    assert problems and all(p.startswith("not_vendor_attested:") for p in problems)
    assert check_sources_from_uses(env, _uses(state)) == []
    # Group counts add up to every receipt used.
    counts = sum(int(s.snapshot_id.rsplit(":", 1)[1]) for s in env.sources)
    assert counts == sum(len(v) for v in _uses(state).values())


def test_state_lineage_is_deterministic_and_tracks_the_panels(panels, state):
    again = build_state_from_frames(panels["close"], panels["volume"], panels["ohlc"],
                                    panels["macro"], require_point_in_time=True)
    assert again.data_provenance["lineage"] == state.data_provenance["lineage"]
    shifted = make_synthetic_bars(years=1, seed=6, asof="2026-12-10")
    other = build_state_from_frames(shifted["close"], shifted["volume"], shifted["ohlc"],
                                    shifted["macro"], require_point_in_time=True)
    a = ProvenanceEnvelope.model_validate(state.data_provenance["lineage"])
    b = ProvenanceEnvelope.model_validate(other.data_provenance["lineage"])
    assert a.output_sha256 != b.output_sha256
    assert a.lineage_sha256 != b.lineage_sha256


def test_state_without_receipts_claims_no_lineage(panels):
    close = panels["close"].copy()
    close.attrs.clear()
    state = build_state_from_frames(close, panels["volume"], panels["ohlc"], None,
                                    require_point_in_time=False)
    assert state.data_provenance["lineage"] is None
    assert state.data_provenance["lineage_error"] is None
    assert _summarize_data_provenance(state.data_provenance)["lineage"] is None


# -- grouping receipts -----------------------------------------------------------


def test_receipt_groups_detect_missing_and_foreign_receipts(state):
    uses = _uses(state)
    env = ProvenanceEnvelope.model_validate(state.data_provenance["lineage"])
    fewer = {"prices": uses["prices"][1:], "macro": uses["macro"]}
    assert check_sources_from_uses(env, fewer) == [
        "sources_without_receipts:1", "receipts_missing_from_lineage:1"]
    assert check_sources_from_uses(env, {"prices": uses["prices"]}) == [
        "sources_without_receipts:1"]
    # Grouping ignores receipt order.
    shuffled = {"prices": list(reversed(uses["prices"])), "macro": uses["macro"]}
    assert sources_from_uses(shuffled) == sources_from_uses(uses)


# -- daily run artifact ----------------------------------------------------------


def test_daily_artifact_carries_the_envelope_only_when_receipts_match(state):
    uses = _uses(state)
    raw = state.data_provenance["lineage"]
    record = _lineage_record(raw, uses)
    assert record["verified"] is True
    assert record["lineage_sha256"] == summarize_lineage(raw)["lineage_sha256"]
    assert record["envelope"] == raw
    json.dumps(record, allow_nan=False)
    assert _lineage_record(raw, {"prices": uses["prices"]}) == {
        "verified": False, "problems": ["sources_without_receipts:1"]}
    broken = json.loads(json.dumps(raw))
    broken["steps"][0]["parents"] = ["0" * 64]
    assert _lineage_record(broken, uses) == {
        "verified": False, "problems": ["envelope_does_not_verify"]}
    assert _lineage_record(None, uses) is None


def test_summary_reports_why_lineage_is_unavailable():
    summary = _summarize_data_provenance({"lineage_error": "lineage_unavailable: x"})
    assert summary["lineage"] is None
    assert summary["lineage_error"] == "lineage_unavailable: x"


# -- local run receipts ----------------------------------------------------------


SPEC = {
    "code_commit": "a" * 40,
    "dirty_tree_sha256": "b" * 64,
    "config": {"alpha": 0.1},
    "model": {"kind": "frozen", "version": "v1"},
    "source_revision_ids": {"prices": "fixture-r1"},
    "calendar": "XNYS-local",
    "seed": 1,
    "train_test_split": {
        "train_end": "2026-03-01T21:00:00+00:00",
        "test_start": "2026-03-02T21:00:00+00:00",
        "test_end": "2026-03-19T21:00:00+00:00",
    },
    "decision_asof": "2026-03-20T21:00:00+00:00",
}


def _evaluate(run_spec, sources):
    return {"n": len(sources["prices"])}, {"seed": run_spec["seed"]}


def _envelope_for(data: bytes, state) -> dict:
    env = ProvenanceEnvelope.model_validate(state.data_provenance["lineage"])
    return env.then(
        "export-fixture", "1", hashlib.sha256(data).hexdigest(),
        performed_at=env.decision_asof,
    ).model_dump(mode="json")


def test_run_receipt_binds_lineage_to_a_replayed_artifact(tmp_path, state):
    data = b"1,2,3"
    (tmp_path / "prices.csv").write_bytes(data)
    lineage = _envelope_for(data, state)
    path = create_local_manifest(tmp_path, SPEC, {"prices": "prices.csv"}, _evaluate,
                                 lineage=lineage)
    receipt = json.loads(path.read_text())
    summary = summarize_lineage(lineage)
    assert receipt["lineage"]["lineage_sha256"] == summary["lineage_sha256"]
    assert receipt["lineage"]["output_sha256"] == hashlib.sha256(data).hexdigest()
    replayed = replay_local_manifest(tmp_path, path, _evaluate)
    assert replayed["lineage"] == receipt["lineage"]
    # Without lineage the receipt (and its id) is what it was before #33.
    plain = create_local_manifest(tmp_path, SPEC, {"prices": "prices.csv"}, _evaluate)
    assert "lineage" not in json.loads(plain.read_text())
    assert replay_local_manifest(tmp_path, plain, _evaluate)["lineage"] is None


def test_run_receipt_refuses_unrelated_or_broken_lineage(tmp_path, state):
    (tmp_path / "prices.csv").write_bytes(b"1,2,3")
    with pytest.raises(ReplayError) as exc:
        create_local_manifest(tmp_path, SPEC, {"prices": "prices.csv"}, _evaluate,
                              lineage=_envelope_for(b"other bytes", state))
    assert exc.value.reason == "LINEAGE_MISMATCH"
    with pytest.raises(ReplayError) as exc:
        create_local_manifest(tmp_path, SPEC, {"prices": "prices.csv"}, _evaluate,
                              lineage={"sources": []})
    assert exc.value.reason == "INVALID_LINEAGE"


def test_edited_lineage_summary_breaks_the_receipt(tmp_path, state):
    data = b"1,2,3"
    (tmp_path / "prices.csv").write_bytes(data)
    path = create_local_manifest(tmp_path, SPEC, {"prices": "prices.csv"}, _evaluate,
                                 lineage=_envelope_for(data, state))
    obj = json.loads(path.read_text())
    obj["lineage"]["validation"] = "failed"
    path.write_text(json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n")
    with pytest.raises(ReplayError) as exc:
        replay_local_manifest(tmp_path, path, _evaluate)
    assert exc.value.reason == "MANIFEST_TAMPERED"
