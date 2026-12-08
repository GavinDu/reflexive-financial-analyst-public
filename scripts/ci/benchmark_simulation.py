"""Deterministic canonical simulation throughput benchmark for CI."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from reflexive.research.backtest import backtest
from rfa.e2e.fixtures import (
    DEFAULT_ASOF,
    FIXTURE_SEED,
    build_fixture,
    canonical_fixture_sha256,
)


def _result_sha256(result: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for key in ("equity", "returns", "turnover", "fees", "held_weights", "drawdown"):
        value = result[key]
        array = value.to_numpy(dtype="<f8", copy=True)
        digest.update(key.encode("utf-8"))
        digest.update(array.tobytes(order="C"))
    digest.update(
        json.dumps(
            result["stats"],
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    )
    return digest.hexdigest()


def _distribution(samples_ns: list[int]) -> dict[str, float]:
    if not samples_ns:
        raise ValueError("benchmark requires at least one measured sample")
    ordered = sorted(samples_ns)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "samples": len(ordered),
        "min_ms": round(ordered[0] / 1_000_000, 6),
        "median_ms": round(statistics.median(ordered) / 1_000_000, 6),
        "p95_ms": round(ordered[p95_index] / 1_000_000, 6),
        "max_ms": round(ordered[-1] / 1_000_000, 6),
        "stdev_ms": round(
            statistics.pstdev(ordered) / 1_000_000 if len(ordered) > 1 else 0.0,
            6,
        ),
    }


def _measure(operation, warmups: int, repeats: int) -> tuple[dict[str, float], list[Any]]:
    for _ in range(warmups):
        operation()
    durations: list[int] = []
    outputs = []
    for _ in range(repeats):
        started = time.perf_counter_ns()
        outputs.append(operation())
        durations.append(time.perf_counter_ns() - started)
    return _distribution(durations), outputs


def benchmark_simulation(
    *,
    periods: int = 2520,
    warmups: int = 3,
    repeats: int = 15,
    seed: int = FIXTURE_SEED,
    asof: str = DEFAULT_ASOF,
    cost_bps: float = 5.0,
    risk_free: float = 0.02,
) -> dict[str, Any]:
    if type(periods) is not int or not 32 <= periods <= 2520:
        raise ValueError("periods must be between 32 and 2520")
    if type(warmups) is not int or not 0 <= warmups <= 20:
        raise ValueError("warmups must be between 0 and 20")
    if type(repeats) is not int or not 3 <= repeats <= 100:
        raise ValueError("repeats must be between 3 and 100")

    fixture = build_fixture(seed=seed, asof=asof, periods=periods)
    fixture_sha = canonical_fixture_sha256(fixture)

    def build_operation() -> str:
        candidate = build_fixture(seed=seed, asof=asof, periods=periods)
        return canonical_fixture_sha256(candidate)

    fixture_distribution, fixture_hashes = _measure(build_operation, warmups, repeats)
    if any(value != fixture_sha for value in fixture_hashes):
        raise RuntimeError("synthetic fixture output changed between benchmark repetitions")

    def simulation_operation() -> tuple[str, dict[str, Any]]:
        result = backtest(
            fixture.close,
            fixture.weights,
            cost_bps=cost_bps,
            risk_free=risk_free,
        )
        return _result_sha256(result), result["stats"]

    simulation_distribution, simulation_outputs = _measure(
        simulation_operation, warmups, repeats
    )
    output_hashes = [item[0] for item in simulation_outputs]
    if len(set(output_hashes)) != 1:
        raise RuntimeError("canonical simulation output changed between benchmark repetitions")

    return {
        "schema": "rfa-simulation-benchmark/1",
        "created_at": datetime.now(UTC).isoformat(),
        "repository": os.getenv("GITHUB_REPOSITORY"),
        "workflow_run_id": os.getenv("GITHUB_RUN_ID"),
        "workflow_run_attempt": os.getenv("GITHUB_RUN_ATTEMPT"),
        "commit_sha": os.getenv("RFA_TESTED_SHA") or os.getenv("GITHUB_SHA"),
        "branch": os.getenv("RFA_TESTED_BRANCH") or os.getenv("GITHUB_REF_NAME"),
        "runner_os": os.getenv("RUNNER_OS"),
        "runner_arch": os.getenv("RUNNER_ARCH"),
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "configuration": {
            "seed": seed,
            "asof": asof,
            "periods": periods,
            "symbols": list(fixture.close.columns),
            "warmups": warmups,
            "repeats": repeats,
            "cost_bps": cost_bps,
            "risk_free": risk_free,
            "engine": "canonical-pandas-numpy",
        },
        "fixture_sha256": fixture_sha,
        "simulation_output_sha256": output_hashes[0],
        "simulation_stats": simulation_outputs[0][1],
        "measurements": {
            "fixture_build_and_validation": fixture_distribution,
            "canonical_backtest": simulation_distribution,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--periods", type=int, default=2520)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = benchmark_simulation(
        periods=args.periods,
        warmups=args.warmups,
        repeats=args.repeats,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
