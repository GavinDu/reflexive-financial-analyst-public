"""Adversarial byte-level manifest tests."""
import pytest

from reflexive.research.artifact_inventory import (
    _artifact_entries,
    freeze_inventory,
    verify_inventory,
)


def test_identical_bytes_replay_and_mutation_detected(tmp_path):
    (tmp_path / "model.bin").write_bytes(b"model-v1")
    (tmp_path / "config.json").write_bytes(b'{"alpha":0.1}')
    manifest = freeze_inventory(tmp_path, ["model.bin", "config.json"])
    assert verify_inventory(tmp_path, manifest)["verified"]
    (tmp_path / "model.bin").write_bytes(b"model-v2")
    with pytest.raises(ValueError, match="content mismatch"):
        verify_inventory(tmp_path, manifest)


def test_missing_artifact_and_forged_receipt_rejected(tmp_path):
    (tmp_path / "data").write_bytes(b"original")
    manifest = freeze_inventory(tmp_path, ["data"])
    (tmp_path / "data").unlink()
    with pytest.raises(ValueError, match="missing"):
        verify_inventory(tmp_path, manifest)
    manifest["inventory_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_inventory(tmp_path, manifest)


@pytest.mark.parametrize("path", ["../outside", "/etc/passwd", "./data", "data/../other"])
def test_path_traversal_rejected(tmp_path, path):
    with pytest.raises(ValueError, match="invalid"):
        freeze_inventory(tmp_path, [path])


def test_symlink_rejected(tmp_path):
    (tmp_path / "data").write_bytes(b"x")
    (tmp_path / "link").symlink_to("data")
    with pytest.raises(ValueError, match="symlink"):
        freeze_inventory(tmp_path, ["link"])


def test_symlinked_inventory_root_fails_closed(tmp_path):
    source = tmp_path / "original"
    source.mkdir()
    (source / "data").write_bytes(b"original")
    linked = tmp_path / "linked"
    linked.symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match="symlinked artifact root"):
        freeze_inventory(linked, ["data"])


def test_duplicate_file_names_and_forged_sizes_do_not_pass(tmp_path):
    (tmp_path / "data").write_bytes(b"fixed")
    with pytest.raises(ValueError, match="unique"):
        freeze_inventory(tmp_path, ["data", "data"])
    manifest = freeze_inventory(tmp_path, ["data"])
    manifest["artifacts"]["data"]["size_bytes"] = 1
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_inventory(tmp_path, manifest)

def test_wrong_type_artifact_entries_preserve_public_rejection(tmp_path):
    (tmp_path / "data").write_bytes(b"fixed")
    manifest = freeze_inventory(tmp_path, ["data"])
    manifest["artifacts"] = []
    with pytest.raises(TypeError, match="invalid artifact inventory mapping"):
        _artifact_entries([])
    with pytest.raises(ValueError, match="invalid artifact inventory mapping") as caught:
        verify_inventory(tmp_path, manifest)
    assert isinstance(caught.value.__cause__, TypeError)
