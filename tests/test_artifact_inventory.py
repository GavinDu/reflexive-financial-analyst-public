"""Adversarial byte-level manifest tests."""
import pytest

from reflexive.research.artifact_inventory import freeze_inventory, verify_inventory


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
