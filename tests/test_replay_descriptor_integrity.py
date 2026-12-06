"""P43 skeptical reviewer: read archive from pinned non-follow file descriptors."""

import os
from hashlib import sha256
from pathlib import Path

import pytest

from reflexive.research import replay


def _record(tmp_path, attached=False):
    doc = {"schema": "rfa/1", "asof": "2026-11-12T15:00:00Z"}
    kwargs = {}
    if attached:
        file = tmp_path / "prices.csv"
        file.write_text("time,price\n2026-11-12,100\n")
        doc["replay_source_receipts"] = {"price": sha256(file.read_bytes()).hexdigest()}
        kwargs["attachments"] = {"price": file}
    report = replay.record_bundle(
        doc, directory=tmp_path / "replay", steps=["brief"], **kwargs
    )
    return Path(report["bundle_path"]), report, doc


def test_fd_pinned_replay_retains_original_deterministic_verification(tmp_path):
    folder, report, doc = _record(tmp_path, attached=True)
    verified = replay.verify_bundle(folder, expected_sha256=report["manifest_sha256"])
    assert verified["status"] == "verified_deterministic_local_replay"
    assert verified["n_attachments"] == 1
    assert verified["broker_execution_allowed"] is False
    assert (
        replay.record_bundle(
            doc,
            directory=tmp_path / "replay",
            steps=["brief"],
            attachments={"price": tmp_path / "prices.csv"},
        )
        == report
    )


def test_fd_read_rejects_named_fifo_without_blocking(tmp_path):
    if not hasattr(os, "mkfifo"):
        pytest.skip("Unix-specific no-follow audit")
    folder, report, _ = _record(tmp_path)
    fifo = folder / "input.json"
    fifo.unlink()
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="linked or oversized"):
        replay.verify_bundle(folder, expected_sha256=report["manifest_sha256"])


def test_fd_read_refuses_hardlink_and_symlink_to_identical_payload(tmp_path):
    folder, report, _ = _record(tmp_path)
    source = tmp_path / "same-bytes"
    source.write_bytes((folder / "input.json").read_bytes())
    target = folder / "input.json"
    target.unlink()
    target.hardlink_to(source)
    with pytest.raises(ValueError, match="linked"):
        replay.verify_bundle(folder, expected_sha256=report["manifest_sha256"])
    target.unlink()
    target.symlink_to(source)
    with pytest.raises(ValueError, match="linked"):
        replay.verify_bundle(folder, expected_sha256=report["manifest_sha256"])


def test_fd_read_refuses_symlinked_parent_bundle_root(tmp_path):
    folder, report, _ = _record(tmp_path)
    alias = tmp_path / "alias"
    alias.symlink_to(folder.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="linked"):
        replay.verify_bundle(
            alias / folder.name, expected_sha256=report["manifest_sha256"]
        )


def test_write_refuses_symlinked_archive_member_without_overwriting_target(tmp_path):
    folder, _report, doc = _record(tmp_path)
    outside = tmp_path / "outside"
    data = (folder / "output.json").read_bytes()
    outside.write_bytes(data)
    (folder / "output.json").unlink()
    (folder / "output.json").symlink_to(outside)
    with pytest.raises(ValueError, match="linked"):
        replay.record_bundle(doc, directory=tmp_path / "replay", steps=["brief"])
    assert outside.read_bytes() == data


def test_fd_replay_rejects_unmanifested_files(tmp_path):
    folder, report, _ = _record(tmp_path)
    (folder / "unknown.bin").write_bytes(b"hidden")
    with pytest.raises(ValueError, match="unexpected replay archive"):
        replay.verify_bundle(folder, expected_sha256=report["manifest_sha256"])


def test_fd_verifier_refuses_noncanonical_folder_alias(tmp_path):
    folder, report, _ = _record(tmp_path)
    renamed = folder.parent / "wrong"
    folder.rename(renamed)
    with pytest.raises(ValueError, match="noncanonical"):
        replay.verify_bundle(renamed, expected_sha256=report["manifest_sha256"])
