"""#155: shared RFA JSON path sources must be pinned, regular and bounded."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rfa import source_files
from rfa.io import MAX_RFA_INPUT_BYTES, load_doc, load_json_object

ROOT = Path(__file__).resolve().parents[1]
DOC = {"schema": "rfa/1", "asof": "2026-11-06T15:00:00Z"}


def _quotes():
    return {
        "SPY": {"bid": 99.9, "ask": 100.1, "asof": "2026-11-06T14:59:00Z"},
    }


def _cli(path):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "rfa-orders"), "--quotes", str(path)],
        input=json.dumps(DOC),
        text=True,
        capture_output=True,
        timeout=15,
        cwd=ROOT,
    
        check=False,)


def test_normal_file_and_inline_json_both_keep_original_contract(tmp_path):
    path = tmp_path / "quotes.json"
    path.write_text(json.dumps(_quotes()), encoding="utf8")
    assert load_json_object(path) == _quotes()
    assert load_json_object(str(path)) == _quotes()
    assert load_json_object(json.dumps(_quotes())) == _quotes()
    doc_path = tmp_path / "doc.json"
    doc_path.write_text(json.dumps(DOC), encoding="utf8")
    assert load_doc(str(doc_path)) == DOC
    assert load_doc(doc_path) == DOC
    command = _cli(path)
    assert command.returncode == 0, command.stderr
    out = json.loads(command.stdout)
    assert out["broker_execution_allowed"] is False
    assert out["order_plan"]["order_submission_authorized"] is False


@pytest.mark.parametrize("kind", ["symlink", "hardlink"])
def test_linked_quote_source_fails_without_partial_cli_output(tmp_path, kind):
    real = tmp_path / "real.json"
    real.write_text(json.dumps(_quotes()))
    path = tmp_path / "quotes.json"
    if kind == "symlink":
        path.symlink_to(real)
    else:
        os.link(real, path)
    with pytest.raises(ValueError, match="linked|unsafe"):
        load_json_object(path)
    with pytest.raises(ValueError, match="linked|unsafe"):
        load_json_object(str(path))
    cli = _cli(path)
    assert cli.returncode != 0
    assert cli.stdout == ""


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO needed")
def test_explicit_fifo_quote_source_never_blocks_without_writer(tmp_path):
    path = tmp_path / "stream.json"
    os.mkfifo(path)
    with pytest.raises(ValueError, match="non-regular"):
        load_json_object(path)
    cli = _cli(path)
    assert cli.returncode != 0
    assert cli.stdout == ""


def test_oversized_sparse_json_refused_before_read(tmp_path, monkeypatch):
    path = tmp_path / "huge.json"
    with path.open("wb") as writer:
        writer.truncate(MAX_RFA_INPUT_BYTES + 1)
    with monkeypatch.context() as patch:
        patch.setattr(
            source_files.os,
            "read",
            lambda *a, **kw: (_ for _ in ()).throw(
                AssertionError("must not read oversize JSON")
            ),
        )
        with pytest.raises(ValueError, match="input byte limit"):
            load_json_object(path)
        with pytest.raises(ValueError, match="input byte limit"):
            load_doc(str(path))
    cli = _cli(path)
    assert cli.returncode != 0
    assert cli.stdout == ""


def test_concurrent_open_source_modification_rejected(tmp_path, monkeypatch):
    path = tmp_path / "quotes.json"
    path.write_text(json.dumps(_quotes()))
    original = source_files.os.fstat
    calls = 0

    def mutate(fd):
        nonlocal calls
        result = original(fd)
        calls += 1
        if calls == 1:
            path.write_text(json.dumps(_quotes()) + " ")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(source_files.os, "fstat", mutate)
        with pytest.raises(ValueError, match="changed during read"):
            load_json_object(path)
    assert calls >= 2


@pytest.mark.parametrize(
    "body,pattern",
    [
        (bytes.fromhex("ff"), "invalid RFA JSON UTF-8"),
        (b'{"SPY":{"bid":NaN}}', "non-finite RFA JSON"),
        (b'{"SPY":{"bid":1,"bid":100}}', "duplicate RFA JSON key"),
        (b'{"SPY"', "invalid RFA JSON"),
    ],
)
def test_invalid_quote_json_source_fails_without_stdout(tmp_path, body, pattern):
    path = tmp_path / "quotes.json"
    path.write_bytes(body)
    with pytest.raises(ValueError, match=pattern):
        load_json_object(path)
    cli = _cli(path)
    assert cli.returncode != 0
    assert cli.stdout == ""
