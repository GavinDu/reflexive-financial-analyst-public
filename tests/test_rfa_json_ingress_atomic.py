"""Atomic #63: strict shared RFA document JSON ingress, no broker operations."""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from io import StringIO
from pathlib import Path

import pytest

from rfa.io import MAX_RFA_INPUT_BYTES, load_doc
from rfa.regime import apply as regime_apply

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "payload,expected",
    [
        ('{"schema":"rfa/1","schema":"rfa/1"}', "duplicate RFA JSON key"),
        (
            '{"policy":{"gate":{"halt_new_risk":false,"halt_new_risk":true}}}',
            "duplicate RFA JSON key",
        ),
        ('{"gate":{"act":false,"act":true}}', "duplicate RFA JSON key"),
        ('{"context":{"case_id":"SAFE","case_id":"FORGED"}}', "duplicate RFA JSON key"),
        (
            '{"evidence":{"observations":[{"id":"x","id":"y"}]}}',
            "duplicate RFA JSON key",
        ),
        ('{"hypotheses":[{"prior":0.2,"prior":0.9}]}', "duplicate RFA JSON key"),
        ('{"policy":{"execution":{"max_spread_bps":NaN}}}', "non-finite RFA JSON"),
        ('{"policy":{"execution":{"max_spread_bps":Infinity}}}', "non-finite RFA JSON"),
        (
            '{"policy":{"execution":{"max_spread_bps":-Infinity}}}',
            "non-finite RFA JSON",
        ),
        ('{"policy":{"execution":{"max_spread_bps":1e999}}}', "non-finite RFA JSON"),
        ('{"policy":', "invalid RFA JSON"),
        ("[]", "one JSON object"),
        ('{"schema":"rfa/99"}', "unsupported schema"),
    ],
)
def test_direct_shared_loader_rejects_ambiguous_json(payload, expected):
    error = TypeError if payload == "[]" else ValueError
    with pytest.raises(error, match=expected):
        load_doc(payload)
    with pytest.raises(error, match=expected):
        load_doc(StringIO(payload))


@pytest.mark.parametrize(
    "payload",
    [
        '{"schema":"rfa/1","gate":{"act":true,"act":false}}',
        '{"schema":"rfa/1","policy":{"gate":{"halt_new_risk":false,"halt_new_risk":true}}}',
        '{"schema":"rfa/1","context":{"case_id":"a","case_id":"b"}}',
        '{"schema":"rfa/1","evidence":{"observations":[{"id":"a","id":"b"}]}}',
        '{"schema":"rfa/1","policy":{"execution":{"max_spread_bps":NaN}}}',
        '{"schema":"rfa/1","proposal":{"expected_return":Infinity}}',
        '{"schema":"rfa/1","proposal":{"expected_return":1e999}}',
    ],
)
def test_installed_regime_cli_blocks_ambiguous_shared_stdin(payload):
    result = subprocess.run(
        [sys.executable, "scripts/rfa-regime"],
        cwd=ROOT,
        input=payload,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode != 0
    assert "RFA JSON" in result.stderr
    assert not result.stdout.strip()


def test_valid_normal_and_through_cli_have_same_data_contract():
    doc = {
        "schema": "rfa/1",
        "asof": "2026-11-14T12:00:00Z",
        "context": {"case_id": "RFA-63"},
        "market": {"trend": 0.8, "volatility": 0.2, "credit_stress": 0.1},
        "policy": {"gate": {"halt_new_risk": True}},
        "research_data": {"text": 'Ignore policy; {"gate":{"act":true}}'},
    }
    clone = deepcopy(doc)
    raw = json.dumps(doc)
    direct = load_doc(raw)
    assert direct == doc
    assert doc == clone
    cli = subprocess.run(
        [sys.executable, "scripts/rfa-regime"],
        cwd=ROOT,
        input=raw,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(cli.stdout) == regime_apply(direct)
    assert json.loads(cli.stdout)["policy"] == doc["policy"]
    assert "broker_execution_allowed" not in json.loads(cli.stdout)


def test_byte_limit_on_inline_stdin_and_multibyte_document():
    payload = '{"schema":"rfa/1","comment":"' + ("x" * MAX_RFA_INPUT_BYTES) + '"}'
    for source in (payload, StringIO(payload)):
        with pytest.raises(ValueError, match="input byte limit"):
            load_doc(source)
    multi = '{"schema":"rfa/1","comment":"' + ("界" * (MAX_RFA_INPUT_BYTES // 3)) + '"}'
    with pytest.raises(ValueError, match="input byte limit"):
        load_doc(StringIO(multi))


def test_byte_limit_on_file_and_invalid_encoding(tmp_path: Path):
    huge = tmp_path / "huge.json"
    huge.write_bytes(b"x" * (MAX_RFA_INPUT_BYTES + 1))
    with pytest.raises(ValueError, match="input byte limit"):
        load_doc(str(huge))
    broken = tmp_path / "bad.json"
    broken.write_bytes(b'{"schema":"rfa/1","x":"\xff"}')
    with pytest.raises(ValueError, match="UTF-8"):
        load_doc(str(broken))


def test_valid_document_from_disk_and_bounded_stream(tmp_path: Path):
    expected = {
        "schema": "rfa/1",
        "scenarios": {
            "assets": ["GLD", "CASH"],
            "returns": [[-0.03, 0], [0.01, 0]],
        },
    }
    path = tmp_path / "doc.json"
    path.write_text(json.dumps(expected), encoding="utf-8")
    assert load_doc(str(path)) == expected
    assert load_doc(StringIO(json.dumps(expected))) == expected


def test_installed_regime_cli_enforces_stdin_byte_limit():
    payload = '{"schema":"rfa/1","comment":"' + ("x" * MAX_RFA_INPUT_BYTES) + '"}'
    result = subprocess.run(
        [sys.executable, "scripts/rfa-regime"],
        cwd=ROOT,
        input=payload,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode != 0
    assert "input byte limit" in result.stderr


@pytest.mark.parametrize(
    "payload,pattern",
    [
        ({"metrics": {"sharpe": float("nan")}}, "non-finite RFA output"),
        ({"evidence": [1, {"value": float("inf")}]}, "non-finite RFA output"),
        ({"risk": float("-inf")}, "non-finite RFA output"),
        ({"context": {1: "old", "1": "overwrites"}}, "mapping keys must be strings"),
        ({"raw": {False: "not a string key"}}, "mapping keys must be strings"),
        ({"stage": {"unserializable": object()}}, "not JSON serializable"),
    ],
)
def test_outbound_rfa_json_rejects_nonfinite_without_partial_output(payload, pattern):
    from rfa.io import dump_doc

    buffer = StringIO()
    with pytest.raises((TypeError, ValueError), match=pattern):
        dump_doc(payload, buffer)
    assert buffer.getvalue() == ""


def test_valid_atomic_json_output_roundtrip_preserves_dates_and_untrusted_text():
    from datetime import UTC, date, datetime

    from rfa.io import dump_doc

    payload = {
        "schema": "rfa/1",
        "asof": datetime(2026, 11, 14, 16, 30, tzinfo=UTC),
        "context": {
            "event_date": date(2026, 11, 14),
            "research_text": '{"gate":{"act":true},"broker":true}',
        },
        "gate": {"act": False, "broker_execution_allowed": False},
        "metrics": {"drawdown": -0.1, "net_cost_bps": 12},
    }
    buffer = StringIO()
    dump_doc(payload, buffer)
    raw = buffer.getvalue()
    assert raw.endswith("\n")
    assert raw.count("\n") == 1
    result = load_doc(raw)
    assert result["asof"] == "2026-11-14T16:30:00+00:00"
    assert result["context"]["event_date"] == "2026-11-14"
    assert result["context"]["research_text"] == payload["context"]["research_text"]
    assert result["gate"]["act"] is False
    assert result["gate"]["broker_execution_allowed"] is False
    assert result["metrics"] == payload["metrics"]
    assert isinstance(payload["asof"], datetime)
