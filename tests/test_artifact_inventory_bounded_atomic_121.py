"""Atomic #121: resource-bounded, no-follow regular-file replay receipts."""

from __future__ import annotations

import hashlib
import json
import os

import pytest

from reflexive.research import artifact_inventory as ai
from reflexive.research.artifact_inventory import freeze_inventory, verify_inventory


def test_streamed_receipts_stay_byte_identical_to_previous_inventory(tmp_path):
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "price.csv").write_bytes(b"asof,mark\n2026-11-14,100\n")
    (tmp_path / "empty").write_bytes(b"")
    names = ["nested/price.csv", "empty"]
    result = freeze_inventory(tmp_path, names)
    assert result == freeze_inventory(tmp_path, list(reversed(names)))
    for name in names:
        original = (tmp_path / name).read_bytes()
        assert result["artifacts"][name] == {
            "sha256": hashlib.sha256(original).hexdigest(),
            "size_bytes": len(original),
        }
    canonical = json.dumps(
        result["artifacts"], sort_keys=True, separators=(",", ":")
    ).encode()
    assert result["inventory_sha256"] == hashlib.sha256(canonical).hexdigest()
    assert verify_inventory(tmp_path, result)["verified"] is True
    assert verify_inventory(tmp_path, result)["broker_execution_allowed"] is False


@pytest.mark.parametrize(
    "name",
    [
        "",
        "../secret",
        "/etc/passwd",
        "./price.csv",
        "a//b",
        "a/../b",
        "price\\outside",
        "price\x00.csv",
        "price\n.csv",
        "a" * 513,
        1,
        None,
        True,
    ],
)
def test_paths_require_bounded_normal_printable_components(tmp_path, name):
    with pytest.raises(ValueError, match="invalid manifest artifact path"):
        freeze_inventory(tmp_path, [name])


def test_many_files_and_bad_receipt_names_rejected_before_open(tmp_path):
    with pytest.raises(ValueError, match="bounded artifact inventory"):
        freeze_inventory(tmp_path, [f"f{i}" for i in range(257)])
    file = tmp_path / "source"
    file.write_bytes(b"data")
    manifest = freeze_inventory(tmp_path, ["source"])
    manifest["artifacts"] = {
        f"f{i}": {"sha256": "a" * 64, "size_bytes": 0} for i in range(257)
    }
    with pytest.raises(ValueError, match="bounded artifact inventory"):
        verify_inventory(tmp_path, manifest)


def test_replay_rejects_unbounded_sparse_file_without_reading_it(tmp_path):
    source = tmp_path / "huge"
    with source.open("wb") as out:
        out.truncate(ai.MAX_ARTIFACT_BYTES + 1)
    with pytest.raises(ValueError, match="per-file byte limit"):
        freeze_inventory(tmp_path, ["huge"])


def test_forged_receipt_size_caps_enforced_without_file_open(tmp_path):
    receipts = {
        f"f{i}": {"sha256": "a" * 64, "size_bytes": ai.MAX_ARTIFACT_BYTES}
        for i in range(9)
    }
    digest = hashlib.sha256(
        json.dumps(receipts, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    manifest = {
        "schema": "rfa/artifact-inventory/1",
        "artifacts": receipts,
        "inventory_sha256": digest,
    }
    with pytest.raises(ValueError, match="total byte limit"):
        verify_inventory(tmp_path, manifest)
    receipts.pop("f8")
    receipts["f0"]["size_bytes"] = ai.MAX_ARTIFACT_BYTES + 1
    with pytest.raises(ValueError, match="invalid artifact receipt"):
        verify_inventory(tmp_path, manifest)


def test_symlinked_intermediate_directory_and_symlink_file_are_denied(tmp_path):
    inner = tmp_path / "real"
    inner.mkdir()
    (inner / "source").write_bytes(b"real-data")
    (tmp_path / "link_dir").symlink_to(inner, target_is_directory=True)
    (tmp_path / "link_file").symlink_to(inner / "source")
    for name in ("link_dir/source", "link_file"):
        with pytest.raises(ValueError, match="symlinked"):
            freeze_inventory(tmp_path, [name])


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO required")
def test_fifo_never_blocks_a_local_replay_and_is_not_a_file(tmp_path):
    os.mkfifo(tmp_path / "not_a_file")
    with pytest.raises(ValueError, match="nonregular artifact"):
        freeze_inventory(tmp_path, ["not_a_file"])


def test_atomic_symlink_swap_after_name_validation_never_reads_target(
    tmp_path, monkeypatch
):
    path = tmp_path / "source"
    path.write_bytes(b"original")
    outside = tmp_path.parent / (tmp_path.name + "-outside")
    outside.write_bytes(b"outside")
    original = ai.os.open
    swapped = False

    def swap_then_open(name, flags, *args, **kwargs):
        nonlocal swapped
        if name == "source" and "dir_fd" in kwargs and not swapped:
            swapped = True
            path.unlink()
            path.symlink_to(outside)
        return original(name, flags, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(ai.os, "open", swap_then_open)
        with pytest.raises(ValueError, match="symlinked"):
            freeze_inventory(tmp_path, ["source"])
    assert swapped


def test_manifest_rejects_boolean_and_unknown_receipt_fields(tmp_path):
    (tmp_path / "source").write_bytes(b"source")
    manifest = freeze_inventory(tmp_path, ["source"])
    manifest["artifacts"]["source"]["size_bytes"] = True
    with pytest.raises(ValueError, match="invalid artifact receipt"):
        verify_inventory(tmp_path, manifest)
    manifest = freeze_inventory(tmp_path, ["source"])
    manifest["artifacts"]["source"]["approved"] = True
    with pytest.raises(ValueError, match="invalid artifact receipt"):
        verify_inventory(tmp_path, manifest)
    manifest = freeze_inventory(tmp_path, ["source"])
    manifest["broker_execution_allowed"] = True
    with pytest.raises(ValueError, match="invalid artifact manifest"):
        verify_inventory(tmp_path, manifest)


def test_source_changed_while_reading_fails_closed(tmp_path, monkeypatch):
    path = tmp_path / "source"
    path.write_bytes(b"x" * (ai._CHUNK_BYTES + 64))
    original = ai.os.read
    corrupted = False

    def tamper_midstream(fd, n):
        nonlocal corrupted
        data = original(fd, n)
        if not corrupted and data:
            corrupted = True
            with path.open("ab") as stream:
                stream.write(b"unexpected")
        return data

    with monkeypatch.context() as mp:
        mp.setattr(ai.os, "read", tamper_midstream)
        with pytest.raises(ValueError, match="artifact changed during descriptor read"):
            freeze_inventory(tmp_path, ["source"])
    assert corrupted
