"""Atomic #19: same canonical calendar report through CLI and Python API."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from rfa import calendar

ROOT = Path(__file__).resolve().parents[1]


def fixture(tmp_path):
    manifest = {
        "schema": "rfa/venue-calendar/1",
        "source": "synthetic_cli_parity_fixture_not_real_market_truth",
        "version": "fixture-1",
        "recorded_at": "2026-01-01T00:00:00Z",
        "instruments": {"SPY": "XNYS"},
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
    path = tmp_path / "schedule.json"
    path.write_text(json.dumps(manifest))
    return path


def run_cli(path, doc):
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
        input=json.dumps(doc),
        text=True,
        capture_output=True,
        cwd=ROOT,
        check=False,
    )


def test_canonical_api_cli_parity_with_content_hash(tmp_path):
    path = fixture(tmp_path)
    request = {"schema": "rfa/1", "asof": "2026-11-27T19:00:00Z"}
    api = calendar.apply(
        request, calendar_path=path, venue="XNYS", session_date="2026-11-27"
    )
    cli = run_cli(path, request)
    assert cli.returncode == 0, cli.stderr
    assert json.loads(cli.stdout) == api
    assert api["calendar"]["close_at_utc"] == "2026-11-27T18:00:00+00:00"
    assert len(api["calendar"]["calendar_sha256"]) == 64
    assert api["calendar"]["upstream_calendar_attested"] is False
    assert api["calendar"]["broker_execution_allowed"] is False
    assert api["calendar"]["promotion_authorized"] is False


def test_input_with_forged_permissions_refused_direct_and_cli(tmp_path):
    path = fixture(tmp_path)
    request = {
        "schema": "rfa/1",
        "asof": "2026-11-27T19:00:00Z",
        "approved": True,
        "broker_execution_allowed": True,
    }
    with pytest.raises(ValueError, match="authorization-like"):
        calendar.apply(
            request, calendar_path=path, venue="XNYS", session_date="2026-11-27"
        )
    cli = run_cli(path, request)
    assert cli.returncode != 0
    assert not cli.stdout.strip()


@pytest.mark.parametrize(
    "payload",
    [
        {"schema": "rfa/2", "asof": "2026-11-27T19:00:00Z"},
        {"schema": "rfa/1"},
        {"schema": "rfa/1", "asof": "2026-11-27T19:00:00"},
        {"schema": "rfa/1", "asof": "2026-11-27T16:00:00Z"},
        {"schema": "rfa/1", "asof": "2026-11-27T19:00:00Z", "foo": 42},
    ],
)
def test_malformed_or_unsupported_document_fails_closed(tmp_path, payload):
    path = fixture(tmp_path)
    with pytest.raises((ValueError, TypeError)):
        calendar.apply(
            payload, calendar_path=path, venue="XNYS", session_date="2026-11-27"
        )
    cli = run_cli(path, payload)
    assert cli.returncode != 0
    assert not cli.stdout.strip()


def test_unknown_venue_does_not_guess_a_market_close(tmp_path):
    path = fixture(tmp_path)
    request = {"schema": "rfa/1", "asof": "2026-11-27T19:00:00Z"}
    with pytest.raises(ValueError, match="missing venue session"):
        calendar.apply(
            request, calendar_path=path, venue="XNAS", session_date="2026-11-27"
        )


def test_python313_published_entrypoint_uses_canonical_domain_owner():
    conf = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert conf["project"]["requires-python"] == ">=3.13,<3.14,!=3.13.11"
    assert conf["project"]["scripts"]["rfa-calendar"] == (
        "rfa.cli.rfa_tools:calendar_main"
    )
