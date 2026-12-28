"""#133: bounded CSV ingest before parsing is a local research source boundary."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rfa import source_files
from rfa.book import (
    MAX_HOLDINGS_CSV_BYTES,
    MAX_HOLDINGS_CSV_ROWS,
)
from rfa.book import (
    apply as book,
)

ROOT = Path(__file__).resolve().parents[1]
DOCUMENT = {"schema": "rfa/1", "asof": "2026-11-14T15:00:00Z"}


def _cli(path: Path):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "rfa-book"), "--holdings", str(path)],
        input=json.dumps(DOCUMENT),
        text=True,
        capture_output=True,
        cwd=ROOT,
        timeout=15,
        check=False,
    )


def _source(tmp_path, content="ticker,quantity,market_value\nSPY,10,5000\n"):
    path = tmp_path / "holdings.csv"
    path.write_text(content, encoding="utf-8")
    return path


def test_normal_csv_valid_source_cli_api_parity_and_no_execution_authority(tmp_path):
    path = _source(
        tmp_path,
        "ticker,quantity,market_value,account\n"
        "SPY,10,5000,taxable\nCASH,,1000,savings\n",
    )
    direct = book(DOCUMENT, holdings_file=str(path))
    cli = _cli(path)
    assert cli.returncode == 0, cli.stderr
    assert json.loads(cli.stdout) == direct
    assert direct["book"]["total_market_value"] == pytest.approx(6000)
    assert direct.get("broker_execution_allowed") is not True
    assert direct.get("promotion_authorized") is not True


@pytest.mark.parametrize("kind", ["symlink", "hardlink"])
def test_linked_holdings_csv_denied_without_partial_report(tmp_path, kind):
    real = tmp_path / "real.csv"
    real.write_text("ticker,market_value\nSPY,5000\n")
    path = tmp_path / "holdings.csv"
    if kind == "symlink":
        path.symlink_to(real)
    else:
        os.link(real, path)
    with pytest.raises(ValueError, match="holdings CSV linked|unsafe"):
        book(DOCUMENT, holdings_file=str(path))
    cli = _cli(path)
    assert cli.returncode != 0
    assert cli.stdout == ""


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO required")
def test_fifo_csv_fails_nonblocking_without_writer(tmp_path):
    path = tmp_path / "holdings.csv"
    os.mkfifo(path)
    with pytest.raises(ValueError, match="non-regular"):
        book(DOCUMENT, holdings_file=str(path))
    cli = _cli(path)
    assert cli.returncode != 0
    assert cli.stdout == ""


def test_sparse_oversized_csv_rejected_before_csv_or_read(tmp_path, monkeypatch):
    path = tmp_path / "holdings.csv"
    with path.open("wb") as fh:
        fh.truncate(MAX_HOLDINGS_CSV_BYTES + 1)
    with monkeypatch.context() as patch:
        patch.setattr(
            source_files.os,
            "read",
            lambda fd, count: (_ for _ in ()).throw(
                AssertionError("oversized CSV must not be read")
            ),
        )
        with pytest.raises(ValueError, match="bounded byte limit"):
            book(DOCUMENT, holdings_file=str(path))
    cli = _cli(path)
    assert cli.returncode != 0
    assert cli.stdout == ""


def test_csv_row_limit_checked_in_stream_not_after_unbounded_materialization(tmp_path):
    assert MAX_HOLDINGS_CSV_ROWS == 10_000
    path = _source(
        tmp_path,
        "ticker,quantity,market_value\n" + "SPY,1,100\n" * (MAX_HOLDINGS_CSV_ROWS + 1),
    )
    assert path.stat().st_size < MAX_HOLDINGS_CSV_BYTES
    with pytest.raises(ValueError, match="bounded row inventory"):
        book(DOCUMENT, holdings_file=str(path))
    cli = _cli(path)
    assert cli.returncode != 0
    assert cli.stdout == ""


def test_csv_inclusive_row_boundary_accepts_finite_book(tmp_path):
    path = _source(
        tmp_path,
        "ticker,quantity,market_value\n" + "SPY,1,1\n" * MAX_HOLDINGS_CSV_ROWS,
    )
    result = book(DOCUMENT, holdings_file=str(path))
    assert len(result["book"]["account_positions"]) == MAX_HOLDINGS_CSV_ROWS
    assert [p["quantity"] for p in result["book"]["positions"]] == [MAX_HOLDINGS_CSV_ROWS]
    assert result["book"]["total_market_value"] == pytest.approx(10_000)


@pytest.mark.parametrize(
    "body,reason",
    [
        (b"ticker,quantity\nSPY,\\xff\n", "book financial"),
        (bytes.fromhex("7469636b65722c7175616e746974790a5350592cff0a"), "valid UTF-8"),
        (b"ticker,ticker\nSPY,GLD\n", "unique named ticker header"),
        (b"ticker,market_value\n,200\n", "book ticker identity"),
        (b"ticker,market_value\nSPY,200,extra\n", "unlabeled extra columns"),
    ],
)
def test_malformed_csv_remains_fail_closed(tmp_path, body, reason):
    path = tmp_path / "holdings.csv"
    path.write_bytes(body)
    with pytest.raises(ValueError, match=reason):
        book(DOCUMENT, holdings_file=str(path))
    cli = _cli(path)
    assert cli.returncode != 0
    assert cli.stdout == ""


def test_csv_source_mutation_after_descriptor_open_rejected(tmp_path, monkeypatch):
    path = _source(tmp_path)
    original_fstat = source_files.os.fstat
    seen = 0

    def change_open_file(fd):
        nonlocal seen
        stat_before = original_fstat(fd)
        seen += 1
        if seen == 1:
            path.write_text("ticker,quantity,market_value\nSPY,1,9000\n")
        return stat_before

    with monkeypatch.context() as patch:
        patch.setattr(source_files.os, "fstat", change_open_file)
        with pytest.raises(ValueError, match="changed during read"):
            book(DOCUMENT, holdings_file=str(path))
    assert seen >= 2
