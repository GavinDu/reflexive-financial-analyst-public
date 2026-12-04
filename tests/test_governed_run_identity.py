"""Adversarial public run identity: reproducible hashes, PIT and secret bounds."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest

from reflexive.research.governed_run_identity import (
    _public_config,
    _utc,
    build_governed_run_identity,
    verify_governed_run_identity,
)
from reflexive.research.replay import record_bundle, verify_bundle


def _sha(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def _spec(paths: dict[str, str]) -> dict:
    return {
        "python_version": "3.13.5",
        "code_commit": "a" * 40,
        "dirty_tree_sha256": "b" * 64,
        "dependency_lock_sha256": "c" * 64,
        "model_fingerprints": {"baseline": "d" * 64},
        "feature_fingerprints": {"price": "e" * 64},
        "graph_fingerprints": {},
        "prompt_fingerprints": {},
        "scenario_policy_sha256": "f" * 64,
        "calibration_policy_sha256": "0" * 64,
        "stage_fingerprints": {"gate": "1" * 64},
        "source_revisions": {
            "market": {
                "revision_id": "vendor-bundle-v1",
                "path": "prices.csv",
                "sha256": paths["prices.csv"],
                "first_available_at": "2026-11-10T18:00:00-05:00",
            },
        },
        "venue_calendars": {
            "XNYS": {
                "version": "XNYS-2026-v2",
                "path": "calendar.json",
                "sha256": paths["calendar.json"],
            }
        },
        "universe": ["SPY", "CASH"],
        "horizon_sessions": 21,
        "seed": 413,
        "fold": {
            "train_start": "2026-01-01T00:00:00Z",
            "train_end": "2026-09-30T23:00:00Z",
            "test_start": "2026-10-02T00:00:00Z",
            "test_end": "2026-11-10T23:00:00Z",
            "purge_sessions": 1,
        },
        "decision_asof": "2026-11-12T15:00:00Z",
    }


def _fixture(tmp_path: Path):
    (tmp_path / "prices.csv").write_bytes(b"time,close\n2026-11-10,100\n")
    (tmp_path / "calendar.json").write_bytes(b'{"exchange":"XNYS","version":2}')
    paths = {p: _sha((tmp_path / p).read_bytes())
             for p in ("prices.csv", "calendar.json")}
    spec = _spec(paths)
    config = {
        "engine": "nautilus", "slippage_bps": 9,
        "credential": {"api_key": "this-secret-is-not-for-public-manifests",
                       "password": "1234"},
        "nested": [{"access_token": "very-sensitive", "max_loss": 0.03}],
    }
    return spec, config


def _make(tmp_path: Path, spec: dict | None = None,
          config: dict | None = None, replay_sha: str = "8" * 64):
    if spec is None or config is None:
        basic_spec, basic_config = _fixture(tmp_path)
        spec = basic_spec if spec is None else spec
        config = basic_config if config is None else config
    return build_governed_run_identity(
        root=tmp_path, names=["prices.csv", "calendar.json"],
        spec=spec, config=config, replay_bundle_sha256=replay_sha)


def _verify(tmp_path: Path, manifest: dict):
    return verify_governed_run_identity(
        root=tmp_path, manifest=manifest,
        expected_sha256=manifest["manifest_sha256"])


def test_same_declared_identity_is_byte_stable_and_redacts_secrets(tmp_path):
    doc = _make(tmp_path)
    second = _make(tmp_path, spec=deepcopy(doc["spec"]),
                   config={"engine": "nautilus", "slippage_bps": 9,
                           "credential": {"api_key": "different-secret",
                                          "password": "new"},
                           "nested": [{"access_token": "new-token",
                                       "max_loss": 0.03}]})
    assert doc == second
    public = str(doc)
    for secret in ("this-secret", "1234", "very-sensitive", "different-secret"):
        assert secret not in public
    assert set(doc["redacted_paths"]) == {
        "credential", "nested/0/access_token"}
    assert doc["public_config"]["credential"] == "<redacted>"
    assert _verify(tmp_path, doc)["verified_public_local_identity"]
    assert doc["broker_execution_allowed"] is False
    assert doc["first_available_source_truth_attested"] is False


def test_external_digest_detects_any_mutation_of_governed_identity(tmp_path):
    doc = _make(tmp_path)
    for mutate in (
        lambda d: d["spec"].update(seed=1),
        lambda d: d["spec"]["model_fingerprints"].update(baseline="0" * 64),
        lambda d: d["spec"]["venue_calendars"]["XNYS"].update(version="counterfeit"),
        lambda d: d["spec"]["fold"].update(test_start="2026-08-01T00:00:00Z"),
        lambda d: d["spec"].update(code_commit="b" * 40),
        lambda d: d.update(replay_bundle_sha256="0" * 64),
        lambda d: d["public_config"].update(slippage_bps=0),
        lambda d: d["spec"]["source_revisions"]["market"].update(
            first_available_at="2026-11-11T00:00:00Z"),
    ):
        bad = deepcopy(doc)
        mutate(bad)
        with pytest.raises(ValueError, match="digest"):
            _verify(tmp_path, bad)


def test_source_data_corruption_deletion_and_calendar_revisions_fail(tmp_path):
    doc = _make(tmp_path)
    price = tmp_path / "prices.csv"
    price.write_text("time,close\n2026-11-10,130\n")
    with pytest.raises(ValueError, match="content mismatch"):
        _verify(tmp_path, doc)
    price.unlink()
    with pytest.raises(ValueError, match="missing"):
        _verify(tmp_path, doc)
    price.write_bytes(b"time,close\n2026-11-10,100\n")
    (tmp_path / "calendar.json").write_bytes(b'{"exchange":"XNYS","version":3}')
    with pytest.raises(ValueError, match="content mismatch"):
        _verify(tmp_path, doc)


@pytest.mark.parametrize("mutate,pattern", [
    (lambda s: s.update(python_version="3.11"), "Python 3.13.5"),
    (lambda s: s.update(python_version="3.12"), "Python 3.13.5"),
    (lambda s: s.update(python_version="3.13"), "Python 3.13.5"),
    (lambda s: s.update(python_version="3.13.6"), "Python 3.13.5"),
    (lambda s: s.update(seed=True), "seed"),
    (lambda s: s["fold"].update(test_start="2026-09-01T00:00:00Z"),
     "lookahead or misordered"),
    (lambda s: s["fold"].update(train_end="2026-12-01T00:00:00Z"),
     "lookahead or misordered"),
    (lambda s: s["source_revisions"]["market"].update(
        first_available_at="2026-11-12T16:00:00Z"), "first available after"),
    (lambda s: s["source_revisions"]["market"].update(sha256="0" * 64),
     "bytes not bound"),
    (lambda s: s["venue_calendars"]["XNYS"].update(path="nonexistent.json"),
     "bytes not bound"),
    (lambda s: s.pop("calibration_policy_sha256"), "missing or unknown"),
    (lambda s: s["model_fingerprints"].update(baseline="not-a-sha"),
     "SHA-256"),
    (lambda s: s["fold"].update(purge_sessions=-1), "purge"),
    (lambda s: s.update(universe=["SPY", "SPY"]), "duplicate"),
])
def test_invalid_run_identity_is_never_recorded(tmp_path, mutate, pattern):
    spec, config = _fixture(tmp_path)
    mutate(spec)
    with pytest.raises(ValueError, match=pattern):
        _make(tmp_path, spec=spec, config=config)


def test_public_config_rejects_unmasked_credential_and_nonfinite(tmp_path):
    spec, config = _fixture(tmp_path)
    config["notes"] = "Bearer leakedSecret987"
    with pytest.raises(ValueError, match="unsafe"):
        _make(tmp_path, spec=spec, config=config)
    config["notes"] = "routine run"
    config["slippage_bps"] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        _make(tmp_path, spec=spec, config=config)


def test_public_run_identity_links_to_actual_allowlisted_offline_replay(tmp_path):
    spec, config = _fixture(tmp_path)
    doc = {"schema": "rfa/1", "asof": spec["decision_asof"],
           "policy": {"allocation": {"es_budget": .10}},
           "proposal": {"status": "candidate", "assets": ["SPY", "CASH"],
                        "weights": [.5, .5], "cvar": .01},
           "replay_source_receipts": {
               "prices": _sha((tmp_path / "prices.csv").read_bytes()),
           }}
    bundled = record_bundle(
        doc, directory=tmp_path / "archive", steps=["gate", "brief"],
        attachments={"prices": tmp_path / "prices.csv"})
    identity = _make(tmp_path, spec=spec, config=config,
                     replay_sha=bundled["manifest_sha256"])
    verified = _verify(tmp_path, identity)
    assert verified["replay_bundle_sha256"] == bundled["manifest_sha256"]
    assert verify_bundle(bundled["bundle_path"],
                         expected_sha256=bundled["manifest_sha256"])
    assert verified["source_truth_attested"] is False
    assert verified["broker_execution_allowed"] is False


def test_cyclic_public_config_dict_and_list_fail_before_manifest_hash(tmp_path):
    spec, _ = _fixture(tmp_path)
    cyclic_dict = {}
    cyclic_dict["nested"] = cyclic_dict
    with pytest.raises(ValueError, match="cyclic public config"):
        _make(tmp_path, spec=spec, config=cyclic_dict)
    cyclic_list = []
    cyclic_list.append(cyclic_list)
    with pytest.raises(ValueError, match="cyclic public config"):
        _make(tmp_path, spec=spec, config={"values": cyclic_list})


def test_nested_public_config_depth_budget_enforced(tmp_path):
    spec, _ = _fixture(tmp_path)
    config = {}
    cursor = config
    for _ in range(66):
        child = {}
        cursor["child"] = child
        cursor = child
    with pytest.raises(ValueError, match="nesting depth limit"):
        _make(tmp_path, spec=spec, config=config)


def test_public_config_node_count_budget_enforced(tmp_path):
    spec, _ = _fixture(tmp_path)
    with pytest.raises(ValueError, match="node count limit"):
        _make(tmp_path, spec=spec, config={"observations": [0] * 20001})


def test_large_but_finite_source_config_rejected_by_serialized_byte_limit(tmp_path):
    spec, _ = _fixture(tmp_path)
    source = {f"k{i:04d}": "v" * 400 for i in range(6000)}
    with pytest.raises(ValueError, match="serialized byte limit"):
        _make(tmp_path, spec=spec, config=source)


@pytest.mark.parametrize("bad_key", [1, False, None, "bad\nline", "k" * 129])
def test_public_config_invalid_keys_fail_as_value_error_not_sort_type_error(
        tmp_path, bad_key):
    spec, _ = _fixture(tmp_path)
    config = {"good": 1, bad_key: 2}
    with pytest.raises(ValueError, match="invalid mapping key"):
        _make(tmp_path, spec=spec, config=config)


def test_shared_acyclic_subgraph_is_valid_and_secrets_still_redacted(tmp_path):
    spec, config = _fixture(tmp_path)
    same = [{"risk_cap": 0.015}]
    config["first"] = same
    config["second"] = same
    manifest = _make(tmp_path, spec=spec, config=config)
    assert manifest["public_config"]["first"] == manifest["public_config"]["second"]
    assert manifest["public_config"]["credential"] == "<redacted>"
    assert "this-secret-is-not-for-public-manifests" not in str(manifest)
    assert manifest["redacted_paths"] == ["credential", "nested/0/access_token"]
    assert _verify(tmp_path, manifest)["verified_public_local_identity"] is True
    assert manifest["first_available_source_truth_attested"] is False
    assert manifest["new_risk_authorized"] is False
    assert manifest["broker_execution_allowed"] is False

def test_private_identity_parsers_distinguish_type_and_value():
    with pytest.raises(TypeError, match="missing offset-aware"):
        _utc(None, "decision_asof")
    with pytest.raises(ValueError, match="timezone required"):
        _utc("2026-11-12", "decision_asof")
    with pytest.raises(TypeError, match="must be a mapping"):
        _public_config([])
    with pytest.raises(ValueError, match="nonfinite"):
        _public_config({"value": float("inf")})


def test_wrong_type_identity_clock_preserves_public_rejection(tmp_path):
    spec, config = _fixture(tmp_path)
    spec["decision_asof"] = None
    with pytest.raises(ValueError, match="missing offset-aware") as caught:
        _make(tmp_path, spec=spec, config=config)
    assert isinstance(caught.value.__cause__, TypeError)


def test_wrong_type_identity_config_preserves_public_rejection(tmp_path):
    spec, _ = _fixture(tmp_path)
    with pytest.raises(ValueError, match="must be a mapping") as caught:
        _make(tmp_path, spec=spec, config=[])
    assert isinstance(caught.value.__cause__, TypeError)
