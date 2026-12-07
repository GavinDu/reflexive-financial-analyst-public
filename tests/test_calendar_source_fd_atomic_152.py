"""#152: venue session sources must be pinned, bounded, strict JSON."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from data_loader.market_calendar import MAX_CALENDAR_SOURCE_BYTES, VenueCalendar
from rfa import calendar

ROOT = Path(__file__).resolve().parents[1]
DOC = {"schema": "rfa/1", "asof": "2026-11-27T19:00:00Z"}


def _manifest():
    return {
        "schema": "rfa/venue-calendar/1",
        "source": "self_declared_fixture_not_upstream_truth",
        "version": "fixture-v1",
        "recorded_at": "2026-01-01T00:00:00Z",
        "instruments": {"SPY": "XNYS", "BTC-USD": "CRYPTO_UTC"},
        "sessions": [
            {
                "venue": "XNYS",
                "date": "2026-11-27",
                "status": "open",
                "recorded_at": "2026-01-02T00:00:00Z",
                "timezone": "America/New_York",
                "opens_local": "09:30",
                "closes_local": "13:00",
            }
        ],
    }


def _write(tmp_path, raw=None):
    path = tmp_path / "calendar.json"
    path.write_bytes(
        json.dumps(_manifest(), sort_keys=True).encode("utf8") if raw is None else raw,
    )
    return path


def _cli(path):
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "rfa-calendar"),
            "--calendar",
            str(path),
            "--venue",
            "XNYS",
            "--session-date",
            "2026-11-27",
        ],
        input=json.dumps(DOC),
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
        timeout=15,
    )


def test_valid_regular_calendar_source_domain_and_cli_parity(tmp_path):
    path = _write(tmp_path)
    value = VenueCalendar.from_file(path)
    assert value.venue_for("SPY") == "XNYS"
    assert (
        value.close_at(
            "2026-11-27", venue="XNYS", decision_asof="2026-11-27T19:00:00Z"
        ).hour
        == 18
    )
    direct = calendar.apply(
        DOC, calendar_path=path, venue="XNYS", session_date="2026-11-27"
    )
    result = _cli(path)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == direct
    assert direct["calendar"]["broker_execution_allowed"] is False
    assert direct["calendar"]["promotion_authorized"] is False
    assert direct["calendar"]["upstream_calendar_attested"] is False


@pytest.mark.parametrize("kind", ["symlink", "hardlink"])
def test_linked_calendar_source_does_not_override_market_close(tmp_path, kind):
    real = tmp_path / "real.json"
    real.write_text(json.dumps(_manifest()))
    path = tmp_path / "calendar.json"
    if kind == "symlink":
        path.symlink_to(real)
    else:
        os.link(real, path)
    with pytest.raises(ValueError, match="linked|unsafe"):
        VenueCalendar.from_file(path)
    cli = _cli(path)
    assert cli.returncode != 0
    assert cli.stdout == ""


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO needed")
def test_fifo_fails_without_waiting_for_a_writer(tmp_path):
    path = tmp_path / "calendar.json"
    os.mkfifo(path)
    with pytest.raises(ValueError, match="non-regular"):
        VenueCalendar.from_file(path)
    cli = _cli(path)
    assert cli.returncode != 0
    assert cli.stdout == ""


def test_sparse_oversize_calendar_refused_before_json_parser(tmp_path):
    path = tmp_path / "oversize.json"
    with path.open("wb") as writer:
        writer.truncate(MAX_CALENDAR_SOURCE_BYTES + 1)
    with pytest.raises(ValueError, match="bounded byte limit"):
        VenueCalendar.from_file(path)
    cli = _cli(path)
    assert cli.returncode != 0
    assert cli.stdout == ""


@pytest.mark.parametrize(
    "edit,pattern",
    [
        (
            lambda text: text.replace(
                '"closes_local": "13:00"',
                '"closes_local":"13:00","closes_local":"16:00"',
            ),
            "duplicate venue calendar JSON key",
        ),
        (
            lambda text: text.replace(
                '"SPY": "XNYS"', '"SPY":"CRYPTO_UTC","SPY":"XNYS"'
            ),
            "duplicate venue calendar JSON key",
        ),
        (
            lambda text: text.replace('"version": "fixture-v1"', '"version": NaN'),
            "nonfinite venue calendar JSON constant",
        ),
        (
            lambda text: text.replace('"version": "fixture-v1"', '"version": Infinity'),
            "nonfinite venue calendar JSON constant",
        ),
    ],
)
def test_duplicate_or_nonfinite_schedule_fails_closed(tmp_path, edit, pattern):
    original = json.dumps(_manifest(), sort_keys=True)
    altered = edit(original)
    assert altered != original
    path = _write(tmp_path, altered.encode())
    with pytest.raises(ValueError, match=pattern):
        VenueCalendar.from_file(path)
    cli = _cli(path)
    assert cli.returncode != 0
    assert cli.stdout == ""


@pytest.mark.parametrize(
    "raw,pattern",
    [
        (bytes.fromhex("ff"), "valid venue calendar JSON|invalid venue calendar JSON"),
        (b"{", "invalid venue calendar JSON"),
        (b"[]", "must be an object"),
        (b"{}", "invalid versioned venue calendar manifest"),
    ],
)
def test_invalid_encoding_or_json_denied_without_cli_stdout(tmp_path, raw, pattern):
    path = _write(tmp_path, raw)
    error = TypeError if raw == b"[]" else ValueError
    with pytest.raises(error, match=pattern):
        VenueCalendar.from_file(path)
    cli = _cli(path)
    assert cli.returncode != 0
    assert cli.stdout == ""
