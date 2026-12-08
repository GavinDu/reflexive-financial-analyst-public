"""Tests for deterministic simulation benchmark receipts."""

from __future__ import annotations

import importlib.util
from pathlib import Path

MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "ci" / "benchmark_simulation.py"
)
SPEC = importlib.util.spec_from_file_location("rfa_simulation_benchmark", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
BENCHMARK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCHMARK)


def test_simulation_benchmark_repeats_identical_fixture_and_backtest_outputs():
    result = BENCHMARK.benchmark_simulation(
        periods=64,
        warmups=1,
        repeats=3,
        seed=20261206,
    )

    assert result["schema"] == "rfa-simulation-benchmark/1"
    assert result["configuration"]["periods"] == 64
    assert result["configuration"]["seed"] == 20261206
    assert len(result["fixture_sha256"]) == 64
    assert len(result["simulation_output_sha256"]) == 64
    assert result["simulation_stats"]["n_days"] == 64
    assert result["measurements"]["fixture_build_and_validation"]["samples"] == 3
    assert result["measurements"]["canonical_backtest"]["samples"] == 3
    assert result["measurements"]["canonical_backtest"]["median_ms"] >= 0
