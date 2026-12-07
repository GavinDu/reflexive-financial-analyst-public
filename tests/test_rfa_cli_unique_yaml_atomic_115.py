"""#115: CLI YAML sidecar evidence is bounded, unique and non-executable."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from rfa.book import MAX_BOOK_YAML_BYTES, _load_unique_yaml
from rfa.source_yaml import MAX_SOURCE_YAML_BYTES, load_source_yaml

ROOT = Path(__file__).resolve().parents[1]
DOCUMENT = json.dumps({"schema": "rfa/1", "asof": "2026-11-14T15:00:00Z"})


def _cli(name, option, file):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / name), option, str(file)],
        input=DOCUMENT,
        text=True,
        capture_output=True,
        cwd=ROOT,
        check=False,
    )


@pytest.mark.parametrize(
    "name,option,source",
    [
        (
            "rfa-regime",
            "--file",
            "trend: 0.7\ntrend: -0.9\nvolatility: 0.2\ncredit_stress: 0.1\n",
        ),
        (
            "rfa-regime",
            "--file",
            (
                "trend: 0.7\nvolatility: 0.2\ncredit_stress: 0.1\n"
                "context: {first: 1, first: 2}\n"
            ),
        ),
        (
            "rfa-scenarios",
            "--returns",
            "assets: [SPY, CASH]\nreturns: [[0.01, 0.0]]\nreturns: [[-0.8, 0.0]]\n",
        ),
        (
            "rfa-scenarios",
            "--returns",
            "assets: [SPY, CASH]\nreturns:\n  - {SPY: 0.1, SPY: -0.9}\n",
        ),
        (
            "rfa-regime",
            "--file",
            '{"trend":0.7,"trend":-0.9,"credit_stress":0.1,"volatility":0.2}',
        ),
    ],
)
def test_duplicate_sidecar_keys_never_last_win_in_real_installed_cli(
    tmp_path, name, option, source
):
    file = tmp_path / "untrusted.yaml"
    file.write_text(source, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate RFA sidecar YAML key"):
        load_source_yaml(file, context="RFA sidecar")
    run = _cli(name, option, file)
    assert run.returncode != 0
    assert "duplicate RFA sidecar YAML key" in run.stderr
    assert run.stdout == ""


@pytest.mark.parametrize(
    "bad,pattern",
    [
        (b"trend: \xff\n", "valid UTF-8"),
        (
            (
                "\n".join("  " * i + "level:" for i in range(70))
                + "\n"
                + "  " * 70
                + "val: 1\n"
            ).encode("utf-8"),
            "nesting depth",
        ),
    ],
)
def test_invalid_text_or_depth_refuses_to_run_before_reporting(tmp_path, bad, pattern):
    sidecar = tmp_path / "regime.yaml"
    sidecar.write_bytes(bad)
    with pytest.raises(ValueError, match=pattern):
        load_source_yaml(sidecar, context="RFA sidecar")
    run = _cli("rfa-regime", "--file", sidecar)
    assert run.returncode != 0
    assert run.stdout == ""


def test_bounded_byte_read_before_sidecar_parser(tmp_path):
    file = tmp_path / "regime.yaml"
    with file.open("wb") as handle:
        handle.truncate(MAX_SOURCE_YAML_BYTES + 1)
    with pytest.raises(ValueError, match="bounded byte limit"):
        load_source_yaml(file, context="RFA sidecar")
    run = _cli("rfa-regime", "--file", file)
    assert run.returncode != 0
    assert run.stdout == ""


def test_book_source_parser_is_same_shared_contract(tmp_path):
    path = tmp_path / "price.yaml"
    path.write_text("SPY: 100\nSPY: 1\n", encoding="utf-8")
    assert MAX_BOOK_YAML_BYTES == MAX_SOURCE_YAML_BYTES
    with pytest.raises(ValueError, match="duplicate portfolio YAML key"):
        _load_unique_yaml(path)
    with pytest.raises(ValueError, match="duplicate RFA sidecar YAML key"):
        load_source_yaml(path, context="RFA sidecar")


def test_normal_regime_and_scenarios_sidecars_still_report_research_only(tmp_path):
    regime = tmp_path / "regime.yaml"
    regime.write_text(
        "trend: 0.7\nvolatility: 0.2\ncredit_stress: 0.1\n", encoding="utf-8"
    )
    scenarios = tmp_path / "scenarios.yaml"
    scenarios.write_text(
        "assets: [SPY, CASH]\nreturns: [[0.01, 0.0], [-0.02, 0.0]]\n", encoding="utf-8"
    )
    for name, option, source in (
        ("rfa-regime", "--file", regime),
        ("rfa-scenarios", "--returns", scenarios),
    ):
        run = _cli(name, option, source)
        assert run.returncode == 0, run.stderr
        parsed = json.loads(run.stdout)
        assert parsed["schema"] == "rfa/1"
        assert parsed["asof"] == "2026-11-14T15:00:00Z"
        assert parsed.get("broker_execution_allowed") is not True
        if name == "rfa-regime":
            assert parsed["regime"]["label"] == "expansion"
            assert parsed["regime"]["source_first_available_attested"] is False
        else:
            assert parsed["scenarios"]["historical_count"] == 2
