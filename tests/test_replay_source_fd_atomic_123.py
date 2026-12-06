"""#123: untrusted attached research data use the archive's safe FD reader."""

from __future__ import annotations

import os
from hashlib import sha256
from pathlib import Path

import pytest

from reflexive.research import replay
from reflexive.research.replay import record_bundle, verify_bundle


def _doc():
    return {"schema": "rfa/1", "asof": "2026-11-14T12:00:00Z"}


def _bundle(tmp_path, source):
    doc = _doc()
    doc["replay_source_receipts"] = {"prices": sha256(source.read_bytes()).hexdigest()}
    return record_bundle(
        doc,
        directory=tmp_path / "archive",
        steps=["gate"],
        attachments={"prices": source},
    )


def test_verified_regular_attachment_still_replays_without_broker_authority(tmp_path):
    source = tmp_path / "prices.csv"
    source.write_bytes(b"asof,price\n2026-11-14,100\n")
    result = _bundle(tmp_path, source)
    assert result["n_attachments"] == 1
    assert result["broker_execution_allowed"] is False
    verified = verify_bundle(
        result["bundle_path"], expected_sha256=result["manifest_sha256"]
    )
    assert verified["decision_source_binding_verified"] is True
    assert verified["source_bytes_used_in_calculation_attested"] is False
    assert verified["market_source_truth_attested"] is False
    assert verified["broker_execution_allowed"] is False


def test_single_file_symlink_is_not_accepted_as_attested_market_source(tmp_path):
    real = tmp_path / "actual"
    real.write_bytes(b"trusted?")
    link = tmp_path / "source.csv"
    link.symlink_to(real)
    doc = _doc()
    doc["replay_source_receipts"] = {"prices": sha256(real.read_bytes()).hexdigest()}
    with pytest.raises(ValueError, match="linked"):
        record_bundle(
            doc,
            directory=tmp_path / "archive",
            steps=["gate"],
            attachments={"prices": link},
        )
    assert not (tmp_path / "archive").exists()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO required")
def test_fifo_attachment_fails_immediately_without_blocking_or_archiving(tmp_path):
    fifo = tmp_path / "source.csv"
    os.mkfifo(fifo)
    doc = _doc()
    doc["replay_source_receipts"] = {"prices": "0" * 64}
    with pytest.raises(ValueError, match="linked or oversized"):
        record_bundle(
            doc,
            directory=tmp_path / "archive",
            steps=["gate"],
            attachments={"prices": fifo},
        )
    assert not (tmp_path / "archive").exists()


def test_source_hardlink_is_rejected_as_untrusted_write_alias(tmp_path):
    source = tmp_path / "source.csv"
    source.write_bytes(b"one")
    alias = tmp_path / "alias.csv"
    os.link(source, alias)
    doc = _doc()
    doc["replay_source_receipts"] = {"prices": sha256(source.read_bytes()).hexdigest()}
    with pytest.raises(ValueError, match="linked"):
        record_bundle(
            doc,
            directory=tmp_path / "archive",
            steps=["gate"],
            attachments={"prices": source},
        )
    assert not (tmp_path / "archive").exists()


def test_oversized_sparse_source_is_refused_before_memory_exhaustion(tmp_path):
    source = tmp_path / "source.csv"
    with source.open("wb") as writer:
        writer.truncate(replay._MAX_INPUT_BYTES + 1)
    doc = _doc()
    doc["replay_source_receipts"] = {"prices": "0" * 64}
    with pytest.raises(ValueError, match="oversized"):
        record_bundle(
            doc,
            directory=tmp_path / "archive",
            steps=["gate"],
            attachments={"prices": source},
        )
    assert not (tmp_path / "archive").exists()


def test_source_replaced_by_symlink_at_fd_open_is_never_hashed(tmp_path, monkeypatch):
    source = tmp_path / "source.csv"
    source.write_bytes(b"first")
    outsider = tmp_path / "outsider"
    outsider.write_bytes(b"second")
    doc = _doc()
    doc["replay_source_receipts"] = {"prices": sha256(b"first").hexdigest()}
    original_open = replay.os.open
    swapped = False

    def swap_on_open(path, flags, *args, **kwargs):
        nonlocal swapped
        if path == source.name and "dir_fd" in kwargs and not swapped:
            swapped = True
            source.unlink()
            source.symlink_to(outsider)
        return original_open(path, flags, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(replay.os, "open", swap_on_open)
        with pytest.raises(ValueError, match="linked"):
            record_bundle(
                doc,
                directory=tmp_path / "archive",
                steps=["gate"],
                attachments={"prices": source},
            )
    assert swapped
    assert not (tmp_path / "archive").exists()


def test_source_changed_between_open_and_final_fstat_is_rejected(tmp_path, monkeypatch):
    source = tmp_path / "source.csv"
    source.write_bytes(b"market")
    doc = _doc()
    doc["replay_source_receipts"] = {"prices": sha256(b"market").hexdigest()}
    original_fstat = replay.os.fstat
    source_stats = 0

    def mutate_before_final_stat(fd):
        nonlocal source_stats
        # fstat is used twice by _archive_bytes on the same opened source
        # descriptor. Mutate its metadata before the second snapshot.
        if Path("/proc/self/fd", str(fd)).exists():
            try:
                resolved = Path(os.readlink(f"/proc/self/fd/{fd}"))
            except OSError:
                resolved = None
            if resolved == source:
                source_stats += 1
                if source_stats == 2:
                    old = original_fstat(fd)
                    os.utime(
                        source, ns=(old.st_atime_ns, old.st_mtime_ns + 5_000_000_000)
                    )
        return original_fstat(fd)

    with monkeypatch.context() as mp:
        mp.setattr(replay.os, "fstat", mutate_before_final_stat)
        with pytest.raises(ValueError, match="changed during read"):
            record_bundle(
                doc,
                directory=tmp_path / "archive",
                steps=["gate"],
                attachments={"prices": source},
            )
    assert source_stats >= 2
    assert not (tmp_path / "archive").exists()
