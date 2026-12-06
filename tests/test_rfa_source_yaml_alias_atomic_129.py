"""#129: PyYAML SafeLoader aliases must not create cyclic or huge risk inputs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from rfa.source_yaml import (
    MAX_SOURCE_YAML_EXPANDED_NODES,
    load_source_yaml,
)

ROOT = Path(__file__).resolve().parents[1]
DOC = json.dumps({"schema": "rfa/1", "asof": "2026-11-14T15:00:00Z"})


def _cli(name, option, file):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / name), option, str(file)],
        input=DOC,
        capture_output=True,
        text=True,
        cwd=ROOT,
    
        check=False,)


@pytest.mark.parametrize(
    "name,option,source",
    [
        (
            "rfa-regime",
            "--file",
            (
                "trend: 0.7\nvolatility: 0.2\ncredit_stress: 0.1\n"
                "injected: &cycle {self: *cycle}\n"
            ),
        ),
        (
            "rfa-scenarios",
            "--returns",
            "assets: [SPY, CASH]\nreturns: [[0.01, 0.0]]\ninjected: &cycle [*cycle]\n",
        ),
        (
            "rfa-book",
            "--portfolio",
            "securities: []\ninjected: &cycle {self: *cycle}\n",
        ),
    ],
)
def test_cyclic_alias_mapping_and_sequence_fail_before_any_model_output(
    tmp_path, name, option, source
):
    file = tmp_path / "input.yaml"
    file.write_text(source, encoding="utf-8")
    context = "book" if name == "rfa-book" else "RFA sidecar"
    with pytest.raises(ValueError, match="YAML cyclic alias graph"):
        load_source_yaml(file, context=context)
    run = _cli(name, option, file)
    assert run.returncode != 0
    assert "YAML cyclic alias graph" in run.stderr
    assert run.stdout == ""


def _alias_bomb(depth: int = 21):
    rows = ["n0: &n0 [0]"]
    for i in range(1, depth + 1):
        rows.append(f"n{i}: &n{i} [*n{i - 1}, *n{i - 1}]")
    return "\n".join(rows) + f"\nresult: *n{depth}\n"


@pytest.mark.parametrize(
    "name,option",
    [
        ("rfa-regime", "--file"),
        ("rfa-scenarios", "--returns"),
    ],
)
def test_compact_exponential_alias_graphs_exceed_expanded_budget(
    tmp_path, name, option
):
    file = tmp_path / "input.yaml"
    file.write_text(_alias_bomb(), encoding="utf-8")
    assert file.stat().st_size < 4096
    assert MAX_SOURCE_YAML_EXPANDED_NODES <= 250000
    with pytest.raises(ValueError, match="expanded node budget"):
        load_source_yaml(file, context="RFA sidecar")
    run = _cli(name, option, file)
    assert run.returncode != 0
    assert "expanded node budget" in run.stderr
    assert run.stdout == ""


def test_safe_shared_aliases_preserve_useful_yaml_and_unattested_regime(tmp_path):
    file = tmp_path / "regime.yaml"
    file.write_text(
        "trend: 0.7\nvolatility: 0.2\ncredit_stress: 0.1\n"
        "context: &label {risk: low}\n"
        "other: *label\n",
        encoding="utf-8",
    )
    parsed = load_source_yaml(file, context="RFA sidecar")
    assert parsed["context"] is parsed["other"]
    run = _cli("rfa-regime", "--file", file)
    assert run.returncode == 0, run.stderr
    output = json.loads(run.stdout)
    assert output["regime"]["label"] == "expansion"
    assert output["regime"]["source_first_available_attested"] is False
    assert output.get("broker_execution_allowed") is not True


def test_safe_shared_scenario_rows_are_data_only_and_model_output_stays_hold(tmp_path):
    file = tmp_path / "scenarios.yaml"
    file.write_text(
        "assets: [SPY, CASH]\nrow: &row [0.01, 0.0]\nreturns: [*row, *row]\n",
        encoding="utf-8",
    )
    parsed = load_source_yaml(file, context="RFA sidecar")
    assert parsed["returns"][0] is parsed["returns"][1]
    run = _cli("rfa-scenarios", "--returns", file)
    assert run.returncode == 0, run.stderr
    report = json.loads(run.stdout)
    assert report["scenarios"]["historical_count"] == 2
    assert report["scenarios"]["historical_source_first_known_attested"] is False
    assert report["scenarios"]["broker_execution_allowed"] is False


@pytest.mark.parametrize(
    "name,option",
    [
        ("rfa-regime", "--file"),
        ("rfa-book", "--portfolio"),
    ],
)
def test_unknown_yaml_object_constructor_is_rejected_as_data_only(
    tmp_path, name, option
):
    file = tmp_path / "source.yaml"
    file.write_text(
        "injected: !!python/object/apply:os.system ['echo NOT_ALLOWED']\n",
        encoding="utf-8",
    )
    context = "book" if name == "rfa-book" else "RFA sidecar"
    with pytest.raises(ValueError, match="YAML invalid source constructor"):
        load_source_yaml(file, context=context)
    cli = _cli(name, option, file)
    assert cli.returncode != 0
    assert "YAML invalid source constructor" in cli.stderr
    assert cli.stdout == ""


@pytest.mark.parametrize(
    "name,option,source",
    [
        (
            "rfa-regime",
            "--file",
            (
                "base: &base {trend: 0.7}\n"
                "<<: *base\nvolatility: 0.2\ncredit_stress: 0.1\n"
            ),
        ),
        (
            "rfa-book",
            "--portfolio",
            (
                "defaults: &holding {ticker: SPY, market_value: 5000}\n"
                "securities:\n  - {<<: *holding}\n"
            ),
        ),
    ],
)
def test_merge_aliases_denied_before_py_yaml_can_expand_them(
    tmp_path, name, option, source
):
    file = tmp_path / "source.yaml"
    file.write_text(source, encoding="utf-8")
    context = "book" if name == "rfa-book" else "RFA sidecar"
    with pytest.raises(ValueError, match="YAML merge aliases are not allowed"):
        load_source_yaml(file, context=context)
    run = _cli(name, option, file)
    assert run.returncode != 0
    assert "YAML merge aliases are not allowed" in run.stderr
    assert run.stdout == ""


def test_literal_quoted_less_than_less_than_key_is_not_a_merge_alias(tmp_path):
    file = tmp_path / "regime.yaml"
    file.write_text(
        "'<<': literal\ntrend: 0.7\nvolatility: 0.2\ncredit_stress: 0.1\n",
        encoding="utf-8",
    )
    parsed = load_source_yaml(file, context="RFA sidecar")
    assert parsed["<<"] == "literal"
    run = _cli("rfa-regime", "--file", file)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout)["regime"]["label"] == "expansion"
