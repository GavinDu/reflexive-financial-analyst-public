"""Adversarial deterministic offline reconstruction and artifact custody tests."""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import pytest

from reflexive.research.replay import record_bundle, verify_bundle, run_pipeline

ROOT = Path(__file__).resolve().parents[1]


def _decision():
    return {
        "schema": "rfa/1", "asof": "2026-11-11T14:00:00Z",
        "book": {"total_market_value": 10000, "positions": [
            {"ticker": "SPY", "weight": 0.5, "market_value": 5000, "quantity": 50},
            {"ticker": "CASH", "weight": 0.5, "market_value": 5000},
        ]},
        "policy": {"constraints": {"cash_floor": 0.20},
                   "allocation": {"es_budget": 0.20}},
        "proposal": {"status": "candidate", "assets": ["SPY", "CASH"],
                     "weights": [0.5, 0.5], "cvar": 0.10, "turnover": 0.0},
        "scenarios": {"assets": ["SPY", "CASH"],
                      "returns": [[0.01, 0], [-0.02, 0], [0.005, 0]],
                      "historical_count": 3},
        "order_plan": {"mode": "paper_only", "status": "not_ready",
                       "orders": []},
    }


def test_record_and_reexecute_exact_pure_decision(tmp_path):
    doc = _decision()
    data = tmp_path / "prices.csv"
    data.write_text("date,SPY\n2026-11-10,100\n")
    steps = ["constrain", "gate", "execution_gate"]
    doc["replay_source_receipts"] = {
        "prices": sha256(data.read_bytes()).hexdigest()}
    manifest = record_bundle(doc, directory=tmp_path / "replays",
                             steps=steps, attachments={"prices": data})
    assert manifest["broker_execution_allowed"] is False
    assert manifest["n_steps"] == len(steps)
    replayed = verify_bundle(manifest["bundle_path"],
                             expected_sha256=manifest["manifest_sha256"])
    assert replayed["status"] == "verified_deterministic_local_replay"
    assert replayed["n_attachments"] == 1
    assert replayed["decision_source_binding_verified"] is True
    assert replayed["source_bytes_used_in_calculation_attested"] is False
    assert replayed["externally_attested"] is False
    assert replayed["broker_execution_allowed"] is False
    assert record_bundle(doc, directory=tmp_path / "replays",
                         steps=steps, attachments={"prices": data}) == manifest


def test_attachment_mutation_or_out_of_band_manifest_forgery_is_blocked(tmp_path):
    manifest = record_bundle(_decision(), directory=tmp_path,
                             steps=["constrain", "gate"])
    folder = Path(manifest["bundle_path"])
    (folder / "input.json").write_text('{"schema":"rfa/1","asof":"2099-01-01T00:00:00Z"}')
    with pytest.raises(ValueError, match="input or output"):
        verify_bundle(folder, expected_sha256=manifest["manifest_sha256"])
    # The attacker can update local data AND recompute a local manifest,
    # but not the separately pinned expected digest supplied by reviewer.
    body = json.loads((folder / "manifest.json").read_text())
    body["steps"] = ["brief"]
    (folder / "manifest.json").write_text(json.dumps(body))
    with pytest.raises(ValueError, match="externally pinned"):
        verify_bundle(folder, expected_sha256=manifest["manifest_sha256"])


def test_attachment_mutation_detected_even_after_upstream_file_deleted(tmp_path):
    file = tmp_path / "news.csv"
    file.write_text("event\noriginal\n")
    document = _decision()
    document["replay_source_receipts"] = {
        "news": sha256(file.read_bytes()).hexdigest()}
    manifest = record_bundle(document, directory=tmp_path / "archive",
                             steps=["gate"], attachments={"news": file})
    file.unlink()
    assert verify_bundle(manifest["bundle_path"],
                         expected_sha256=manifest["manifest_sha256"])
    archived = next((Path(manifest["bundle_path"]) / "files").glob("*.bin"))
    archived.write_text("event\nrevised\n")
    with pytest.raises(ValueError, match="archived point-in-time"):
        verify_bundle(manifest["bundle_path"],
                      expected_sha256=manifest["manifest_sha256"])


def test_source_tree_or_dependency_change_blocks_replay(tmp_path, monkeypatch):
    import reflexive.research.replay as replay
    saved = record_bundle(_decision(), directory=tmp_path,
                          steps=["constrain", "gate"])
    runtime = replay._runtime()
    monkeypatch.setattr(replay, "_runtime", lambda: {
        **runtime, "source_tree_sha256": "0" * 64,
    })
    with pytest.raises(ValueError, match="source implementation"):
        verify_bundle(saved["bundle_path"],
                      expected_sha256=saved["manifest_sha256"])


def test_unregistered_step_or_missing_timezone_cannot_execute(tmp_path):
    with pytest.raises(ValueError, match="allowlisted"):
        run_pipeline(_decision(), ["__import__"])
    with pytest.raises(ValueError, match="UTC offset"):
        record_bundle({**_decision(), "asof": "2026-11-11"},
                      directory=tmp_path, steps=["gate"])
    with pytest.raises(ValueError, match="live broker permission"):
        run_pipeline({**_decision(), "broker_execution_allowed": True}, ["gate"])


def test_replay_cli_record_and_verify_without_network_or_broker(tmp_path):
    doc = _decision()
    command = [sys.executable, "scripts/rfa-replay", "--mode", "record",
               "--directory", str(tmp_path), "--steps", "gate"]
    result = subprocess.run(command, cwd=ROOT, input=json.dumps(doc),
                            text=True, capture_output=True, check=True)
    created = json.loads(result.stdout)["replay"]
    assert created["status"] == "research_bundle_recorded"
    command = [sys.executable, "scripts/rfa-replay", "--mode", "verify",
               "--bundle", created["bundle_path"],
               "--expected-sha256", created["manifest_sha256"]]
    checked = subprocess.run(command, cwd=ROOT, text=True,
                             capture_output=True, check=True)
    replay = json.loads(checked.stdout)
    assert replay["replay"]["status"] == "verified_deterministic_local_replay"
    assert replay["broker_execution_allowed"] is False


def test_replay_refuses_unbound_or_mismatched_source_files(tmp_path):
    """A source archive without an input decision receipt proves nothing."""
    original = tmp_path / "input.csv"
    original.write_text("date,SPY\n2026-11-11,100\n")
    newer = tmp_path / "changed.csv"
    newer.write_text("date,SPY\n2026-11-11,120\n")
    with pytest.raises(ValueError, match="decision-attached source receipts"):
        record_bundle(_decision(), directory=tmp_path, steps=["gate"],
                      attachments={"market": original})
    document = _decision()
    document["replay_source_receipts"] = {
        "market": sha256(original.read_bytes()).hexdigest()}
    with pytest.raises(ValueError, match="decision-attached source receipts"):
        record_bundle(document, directory=tmp_path, steps=["gate"],
                      attachments={"market": newer})
    with pytest.raises(ValueError, match="decision-attached source receipts"):
        record_bundle(document, directory=tmp_path, steps=["gate"],
                      attachments={})
    assert not list(tmp_path.glob("*/manifest.json"))


def test_replay_receipt_is_not_an_attestation_and_limits_sources(tmp_path):
    file = tmp_path / "source.csv"
    file.write_text("vintage,amount\n2026-11,1\n")
    doc = _decision()
    doc["replay_source_receipts"] = {
        "source": sha256(file.read_bytes()).hexdigest()}
    b = record_bundle(doc, directory=tmp_path / "archive", steps=["gate"],
                      attachments={"source": file})
    verified = verify_bundle(b["bundle_path"],
                             expected_sha256=b["manifest_sha256"])
    assert verified["decision_source_binding_verified"] is True
    assert verified["source_bytes_used_in_calculation_attested"] is False
    assert verified["market_source_truth_attested"] is False
    assert verified["broker_execution_allowed"] is False
    alias = tmp_path / "symlink.csv"
    alias.symlink_to(file)
    with pytest.raises(ValueError, match="linked"):
        record_bundle(doc, directory=tmp_path, steps=["gate"],
                      attachments={"source": alias})
    lots = {f"asset{i}": file for i in range(33)}
    with pytest.raises(ValueError, match="too many"):
        record_bundle(_decision(), directory=tmp_path, steps=["gate"],
                      attachments=lots)



def test_cli_replay_with_exact_receipt_uses_same_canonical_python_api(tmp_path):
    """Runtime CLI path must bind the same source bytes as the Python API."""
    source = tmp_path / "source.csv"
    source.write_text("day,SPY\n2026-11-11,100\n")
    inventory = tmp_path / "inventory.json"
    inventory.write_text(json.dumps({"prices": str(source)}))
    doc = _decision()
    doc["replay_source_receipts"] = {
        "prices": sha256(source.read_bytes()).hexdigest()}

    cmd = [
        sys.executable, "scripts/rfa-replay", "--mode", "record",
        "--directory", str(tmp_path / "cli-archive"),
        "--steps", "constrain,gate",
        "--files", str(inventory),
    ]
    result = subprocess.run(
        cmd, cwd=ROOT, input=json.dumps(doc),
        capture_output=True, text=True, check=True)
    metadata = json.loads(result.stdout)["replay"]
    assert metadata["n_attachments"] == 1
    directly = record_bundle(
        doc, directory=tmp_path / "cli-archive", steps=["constrain", "gate"],
        attachments={"prices": source})
    assert metadata["manifest_sha256"] == directly["manifest_sha256"]
    verify = subprocess.run([
        sys.executable, "scripts/rfa-replay", "--mode", "verify",
        "--bundle", metadata["bundle_path"],
        "--expected-sha256", metadata["manifest_sha256"],
    ], cwd=ROOT, capture_output=True, text=True, check=True)
    assert json.loads(verify.stdout)["replay"][
        "decision_source_binding_verified"] is True

    unbound = _decision()
    refused = subprocess.run(
        cmd, cwd=ROOT, input=json.dumps(unbound),
        capture_output=True, text=True, check=False)
    assert refused.returncode != 0
    assert "decision-attached source receipts" in refused.stderr
