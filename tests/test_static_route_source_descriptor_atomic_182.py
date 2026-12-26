"""#182: source inventory consumes pinned bounded regular files only."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from rfa import source_files
from rfa.entrypoint_inventory import (
    MAX_ROUTE_SOURCE_BYTES,
    _source_receipt,
    audit_published_routes,
)

ROOT = Path(__file__).resolve().parents[1]


def _source(tmp_path):
    package = tmp_path / "probe"
    package.mkdir()
    path = package / "demo.py"
    path.write_text("def main():\n    return 5\n")
    return path


def test_complete_real_static_inventory_still_hashes_actual_source_bytes():
    audit = audit_published_routes(ROOT)
    assert len(audit["entries"]) == 32
    assert audit == audit_published_routes(ROOT)
    assert audit["runtime"] == "cpython-3.13-excluding-3.13.11"
    assert audit["broker_execution_allowed"] is False
    assert audit["declared_effect_tiers_not_runtime_proof"] is True
    assert audit["dynamic_imports_network_and_sdk_effects_attested"] is False


@pytest.mark.parametrize("kind", ["symlink", "hardlink"])
def test_linked_reviewed_module_cannot_be_mistaken_for_unique_source(tmp_path, kind):
    package = tmp_path / "probe"
    package.mkdir()
    actual = tmp_path / "original.py"
    actual.write_text("def main():\n    return 42\n")
    target = package / "demo.py"
    if kind == "symlink":
        target.symlink_to(actual)
    else:
        os.link(actual, target)
    with pytest.raises(ValueError, match="symlinked|linked|unsafe"):
        _source_receipt(tmp_path, "probe.demo:main")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO test")
def test_source_fifo_without_writer_is_refused_nonblocking(tmp_path):
    folder = tmp_path / "probe"
    folder.mkdir()
    os.mkfifo(folder / "demo.py")
    with pytest.raises(ValueError, match="non-regular|symlinked"):
        _source_receipt(tmp_path, "probe.demo:main")


def test_sparse_oversized_module_fails_before_read_or_ast(tmp_path, monkeypatch):
    path = _source(tmp_path)
    with path.open("wb") as handle:
        handle.truncate(MAX_ROUTE_SOURCE_BYTES + 1)
    with monkeypatch.context() as p:
        p.setattr(
            source_files.os,
            "read",
            lambda *a, **k: (_ for _ in ()).throw(
                AssertionError("oversize source must fail before read")
            ),
        )
        with pytest.raises(ValueError, match="bounded byte limit"):
            _source_receipt(tmp_path, "probe.demo:main")


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "sparse"])
def test_manifest_input_rejected_before_any_route_scan(tmp_path, kind):
    original = ROOT / "pyproject.toml"
    dest = tmp_path / "pyproject.toml"
    if kind == "symlink":
        dest.symlink_to(original)
    elif kind == "hardlink":
        # Never hard-link the real manifest: pytest keeps tmp dirs, so the
        # link would outlive the run and leave the real file with st_nlink > 1.
        # Link a copy staged inside tmp_path instead.
        staged = tmp_path / "original.toml"
        staged.write_bytes(original.read_bytes())
        os.link(staged, dest)
    else:
        with dest.open("wb") as writer:
            writer.truncate(MAX_ROUTE_SOURCE_BYTES + 1)
    with pytest.raises(ValueError, match="manifest|symlink"):
        audit_published_routes(tmp_path)


def test_hardlink_case_leaves_the_real_manifest_unlinked(tmp_path):
    original = ROOT / "pyproject.toml"
    assert os.stat(original).st_nlink == 1
    staged = tmp_path / "original.toml"
    staged.write_bytes(original.read_bytes())
    dest = tmp_path / "pyproject.toml"
    os.link(staged, dest)
    with pytest.raises(ValueError, match="manifest|symlink"):
        audit_published_routes(tmp_path)
    assert os.stat(original).st_nlink == 1


def test_concurrent_module_mutation_rejected_before_receipt(tmp_path, monkeypatch):
    path = _source(tmp_path)
    original = source_files.os.fstat
    calls = 0

    def change(fd):
        nonlocal calls
        before = original(fd)
        calls += 1
        if calls == 1:
            path.write_text("def main():\n    return 999\n")
        return before

    with monkeypatch.context() as patch:
        patch.setattr(source_files.os, "fstat", change)
        with pytest.raises(ValueError, match="source changed during read"):
            _source_receipt(tmp_path, "probe.demo:main")
    assert calls >= 2
