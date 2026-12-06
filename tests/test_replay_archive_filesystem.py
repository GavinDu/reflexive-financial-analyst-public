"""P42 challenger: replay bundles must not trust same-byte linked archives."""

from hashlib import sha256
from pathlib import Path

import pytest

from reflexive.research.replay import record_bundle, verify_bundle


def _doc(source=None):
    doc = {"schema": "rfa/1", "asof": "2026-11-11T14:00:00Z"}
    if source is not None:
        doc["replay_source_receipts"] = {
            "prices": sha256(source.read_bytes()).hexdigest()
        }
    return doc


def _bundle(tmp_path, *, with_source=False):
    if with_source:
        source = tmp_path / "quotes.csv"
        source.write_text("time,SPY\n2026-11-11T14:00:00Z,100\n")
        doc = _doc(source)
        saved = record_bundle(
            doc,
            directory=tmp_path / "records",
            steps=["brief"],
            attachments={"prices": source},
        )
    else:
        doc = _doc()
        saved = record_bundle(doc, directory=tmp_path / "records", steps=["brief"])
    return Path(saved["bundle_path"]), saved["manifest_sha256"], doc


def test_original_content_addressed_bundle_remains_replayable(tmp_path):
    folder, expected, doc = _bundle(tmp_path)
    assert verify_bundle(folder, expected_sha256=expected)["status"] == (
        "verified_deterministic_local_replay"
    )
    assert (
        record_bundle(doc, directory=tmp_path / "records", steps=["brief"])[
            "manifest_sha256"
        ]
        == expected
    )


def test_symlinked_input_is_rejected_even_if_bytes_are_identical(tmp_path):
    folder, expected, doc = _bundle(tmp_path)
    raw = (folder / "input.json").read_bytes()
    external = tmp_path / "external.json"
    external.write_bytes(raw)
    (folder / "input.json").unlink()
    (folder / "input.json").symlink_to(external)
    with pytest.raises(ValueError, match="linked"):
        verify_bundle(folder, expected_sha256=expected)
    with pytest.raises(ValueError, match="linked"):
        record_bundle(doc, directory=tmp_path / "records", steps=["brief"])
    assert external.read_bytes() == raw


def test_manifest_hardlink_same_hash_is_not_a_private_archive(tmp_path):
    folder, expected, _doc_saved = _bundle(tmp_path)
    outside = tmp_path / "shared-manifest.json"
    (folder / "manifest.json").rename(outside)
    (folder / "manifest.json").hardlink_to(outside)
    with pytest.raises(ValueError, match="linked"):
        verify_bundle(folder, expected_sha256=expected)


def test_symlinked_files_directory_with_matching_source_bytes_rejected(tmp_path):
    folder, expected, _ = _bundle(tmp_path, with_source=True)
    files = folder / "files"
    replacement = tmp_path / "external-files"
    files.rename(replacement)
    files.symlink_to(replacement, target_is_directory=True)
    with pytest.raises(ValueError, match="linked"):
        verify_bundle(folder, expected_sha256=expected)


def test_symlinked_archive_folder_is_not_replayable(tmp_path):
    folder, expected, _ = _bundle(tmp_path)
    alias = tmp_path / "other-folder" / expected
    alias.parent.mkdir()
    alias.symlink_to(folder, target_is_directory=True)
    with pytest.raises(ValueError, match="linked"):
        verify_bundle(alias, expected_sha256=expected)


def test_untracked_extra_file_cannot_be_hidden_by_valid_manifest(tmp_path):
    folder, expected, _ = _bundle(tmp_path)
    (folder / "surprise.json").write_text("{}")
    with pytest.raises(ValueError, match="unexpected replay archive"):
        verify_bundle(folder, expected_sha256=expected)


def test_untracked_extra_attachment_cannot_be_hidden(tmp_path):
    folder, expected, _ = _bundle(tmp_path, with_source=True)
    (folder / "files" / ("0" * 64 + ".bin")).write_bytes(b"extra")
    with pytest.raises(ValueError, match="unexpected replay archive"):
        verify_bundle(folder, expected_sha256=expected)
