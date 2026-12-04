"""#163: mutation without open() must still fail the research effect review."""
from __future__ import annotations

import os
from pathlib import Path

from rfa.runtime_effect_audit import deny_research_effects


def test_path_namespace_and_metadata_operations_blocked_even_if_swallowed(tmp_path):
    original = tmp_path / "source.json"
    original.write_text('{"broker_execution_allowed":false}')
    second = tmp_path / "other.json"
    second.write_text("{}")
    destination = tmp_path / "not_a_source.json"
    linked = tmp_path / "linked.json"
    symlinked = tmp_path / "symlink.json"
    directory = tmp_path / "newdir"
    prior = original.read_bytes()
    prior_second = second.read_bytes()
    actions = [
        (lambda: original.unlink(), "filesystem_unlink"),
        (lambda: original.rename(destination), "filesystem_rename"),
        (lambda: original.replace(destination), "filesystem_replace"),
        (lambda: directory.mkdir(), "filesystem_mkdir"),
        (lambda: os.makedirs(directory), "filesystem_makedirs"),
        (lambda: os.remove(second), "filesystem_remove"),
        (lambda: os.link(original, linked), "filesystem_link"),
        (lambda: os.symlink(original, symlinked), "filesystem_symlink"),
        (lambda: os.chmod(original, 0o000), "filesystem_chmod"),
        (lambda: os.utime(original, None), "filesystem_utime"),
        (lambda: os.truncate(original, 1), "filesystem_truncate"),
        (lambda: os.rmdir(tmp_path), "filesystem_rmdir"),
    ]
    with deny_research_effects() as attempted:
        for action, label in actions:
            try:
                action()
            except RuntimeError as exc:
                assert label in str(exc)
    assert attempted == [label for _, label in actions]
    assert original.read_bytes() == prior
    assert second.read_bytes() == prior_second
    assert not directory.exists()
    assert not destination.exists()
    assert not linked.exists() and not symlinked.exists()


def test_preopened_descriptor_write_truncation_and_fd_metadata_blocked(tmp_path):
    original = tmp_path / "already_open.txt"
    original.write_bytes(b"immutable-original")
    fd = os.open(original, os.O_RDWR)
    try:
        actions = [
            (lambda: os.write(fd, b"forged"), "filesystem_fd_write"),
            (lambda: os.ftruncate(fd, 1), "filesystem_fd_ftruncate"),
            (lambda: os.fchmod(fd, 0o000), "filesystem_fd_fchmod"),
        ]
        with deny_research_effects() as attempted:
            for action, label in actions:
                try:
                    action()
                except RuntimeError as exc:
                    assert label in str(exc)
        assert attempted == [label for _, label in actions]
    finally:
        os.close(fd)
    assert original.read_bytes() == b"immutable-original"


def test_read_only_file_inspection_remains_available_under_denial(tmp_path):
    path = tmp_path / "read_only.json"
    path.write_text('{"ok":true}')
    with deny_research_effects() as attempted:
        assert path.is_file()
        assert path.stat().st_size > 0
        assert path.read_text() == '{"ok":true}'
        fd = os.open(path, os.O_RDONLY)
        try:
            assert os.read(fd, 100) == b'{"ok":true}'
        finally:
            os.close(fd)
    assert attempted == []


def test_swallowed_direct_os_rename_still_is_recorded(tmp_path):
    """No clearance when adversarial route catches its own blocked mutation."""
    source = tmp_path / "local-source"
    source.write_text("preserve")
    destination = tmp_path / "fake-approval"
    with deny_research_effects() as attempted:
        try:
            os.rename(source, destination)
        except RuntimeError:
            pass
    assert attempted == ["filesystem_rename"]
    assert source.read_text() == "preserve"
    assert not destination.exists()
