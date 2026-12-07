"""Canonical deterministic, fictional market-data fixtures for offline E2E."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

FIXTURE_SCHEMA = "rfa-e2e-fixture/1"
FIXTURE_SEED = 20261206
DEFAULT_ASOF = "2026-12-04T21:00:00Z"
SYNTHETIC_SYMBOLS = ("SYN_EQ_A", "SYN_BOND_B", "SYN_GOLD_C")
REQUIRED_FACTORS = ("momentum_5d", "volatility_20d", "drawdown")
EXPECTED_OUTPUTS = {
    "final_equity": 1.0620356624161615,
    "total_return": 0.06203566241616154,
    "max_gross_weight": 1.0,
}
NUMERICAL_TOLERANCES = {
    "final_equity": 1e-9,
    "total_return": 1e-9,
    "max_gross_weight": 1e-12,
}


@dataclass(frozen=True)
class SyntheticFixture:
    schema: str
    seed: int
    asof: str
    close: pd.DataFrame
    volume: pd.DataFrame
    factors: pd.DataFrame
    weights: pd.DataFrame
    events: tuple[dict[str, Any], ...]
    expected_outputs: dict[str, float] | None
    numerical_tolerances: dict[str, float]


def build_fixture(
    seed: int = FIXTURE_SEED,
    asof: str = DEFAULT_ASOF,
    periods: int = 64,
) -> SyntheticFixture:
    """Build a fictional, point-in-time-aligned market and portfolio fixture."""
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be an unsigned 32-bit integer")
    if type(periods) is not int or not 32 <= periods <= 2520:
        raise ValueError("periods must be between 32 and 2520")
    end = pd.Timestamp(asof)
    if end.tzinfo is None:
        raise ValueError("asof must include an explicit timezone")
    end = end.tz_convert("UTC")
    index = pd.bdate_range(end=end, periods=periods, tz="UTC")
    rng = np.random.default_rng(seed)
    innovations = rng.normal(
        loc=np.array([0.00025, 0.00008, 0.00015]),
        scale=np.array([0.008, 0.003, 0.006]),
        size=(periods, len(SYNTHETIC_SYMBOLS)),
    )
    close = pd.DataFrame(
        np.round(100.0 * np.exp(np.cumsum(innovations, axis=0)), 2),
        index=index,
        columns=SYNTHETIC_SYMBOLS,
    )
    volume = pd.DataFrame(
        rng.integers(50_000, 500_001, size=close.shape, endpoint=False),
        index=index,
        columns=SYNTHETIC_SYMBOLS,
        dtype="int64",
    )
    returns = close.pct_change().fillna(0.0)
    factors = pd.DataFrame(index=index)
    factors["momentum_5d"] = close.pct_change(5).fillna(0.0).mean(axis=1)
    factors["volatility_20d"] = (
        returns.rolling(20, min_periods=1).std().fillna(0.0).mean(axis=1)
    )
    factors["drawdown"] = (close.div(close.cummax()).sub(1.0)).min(axis=1)
    weights = pd.DataFrame(
        np.tile(np.array([0.40, 0.35, 0.25]), (periods, 1)),
        index=index,
        columns=SYNTHETIC_SYMBOLS,
    )
    event_index = index[min(20, periods - 1)]
    events = (
        {
            "event_id": "SYNTH-EVENT-001",
            "observed_at": event_index.isoformat(),
            "available_at": event_index.isoformat(),
            "event_type": "synthetic_volatility_shock",
            "severity": 0.25,
            "source": "fixture-generator",
        },
    )
    fixture = SyntheticFixture(
        schema=FIXTURE_SCHEMA,
        seed=seed,
        asof=end.isoformat(),
        close=close,
        volume=volume,
        factors=factors,
        weights=weights,
        events=events,
        expected_outputs=(
            dict(EXPECTED_OUTPUTS)
            if seed == FIXTURE_SEED and periods == 64
            else None
        ),
        numerical_tolerances=dict(NUMERICAL_TOLERANCES),
    )
    validate_fixture(fixture)
    return fixture


def validate_fixture(fixture: SyntheticFixture) -> None:
    """Validate numerical, exposure, timestamp, event, and provenance invariants."""
    if fixture.schema != FIXTURE_SCHEMA:
        raise ValueError("unsupported synthetic fixture schema")
    if not isinstance(fixture.close, pd.DataFrame) or fixture.close.empty:
        raise ValueError("synthetic close panel must be non-empty")
    index = fixture.close.index
    if (
        not isinstance(index, pd.DatetimeIndex)
        or index.tz is None
        or not index.is_unique
        or not index.is_monotonic_increasing
    ):
        raise ValueError(
            "synthetic timestamps must be unique, ordered and timezone-aware"
        )
    for name, frame in (
        ("close", fixture.close),
        ("volume", fixture.volume),
        ("factors", fixture.factors),
        ("weights", fixture.weights),
    ):
        if not isinstance(frame, pd.DataFrame) or not frame.index.equals(index):
            raise ValueError(f"{name} timestamps do not match the canonical calendar")
        if (
            not frame.columns.is_unique
            or not np.isfinite(frame.to_numpy(dtype=float)).all()
        ):
            raise ValueError(f"{name} contains duplicate columns or nonfinite values")
    if tuple(fixture.close.columns) != SYNTHETIC_SYMBOLS:
        raise ValueError(
            "synthetic symbol ordering differs from the canonical contract"
        )
    if not set(REQUIRED_FACTORS).issubset(fixture.factors.columns):
        raise ValueError("required synthetic factors are missing")
    close_values = fixture.close.to_numpy(dtype=float)
    if (close_values <= 0).any():
        raise ValueError("synthetic prices must be positive")
    if not np.allclose(
        close_values * 100.0, np.rint(close_values * 100.0), rtol=0.0, atol=1e-8
    ):
        raise ValueError("synthetic equity prices must use the USD cent grid")
    if (fixture.volume.to_numpy(dtype=float) < 0).any():
        raise ValueError("synthetic volume must be nonnegative")
    weights = fixture.weights.to_numpy(dtype=float)
    gross = np.abs(weights).sum(axis=1)
    if (weights < 0).any() or (gross > 1.0 + 1e-12).any():
        raise ValueError("synthetic portfolio weights must be long-only and unlevered")
    if (weights.sum(axis=1) > 1.0 + 1e-12).any():
        raise ValueError("synthetic portfolio weights exceed fully funded capital")
    if (
        fixture.expected_outputs is not None
        and (
            set(fixture.expected_outputs) != set(EXPECTED_OUTPUTS)
            or not np.isfinite(list(fixture.expected_outputs.values())).all()
        )
    ):
        raise ValueError("synthetic expected outputs are malformed")
    if set(fixture.numerical_tolerances) != set(NUMERICAL_TOLERANCES) or any(
        not np.isfinite(value) or value <= 0
        for value in fixture.numerical_tolerances.values()
    ):
        raise ValueError("synthetic numerical tolerances are invalid")
    previous = None
    for event in fixture.events:
        observed = pd.Timestamp(event["observed_at"])
        available = pd.Timestamp(event["available_at"])
        if observed.tzinfo is None or available.tzinfo is None or available < observed:
            raise ValueError("synthetic event clocks or provenance are invalid")
        if previous is not None and observed < previous:
            raise ValueError("synthetic events are not chronologically ordered")
        previous = observed


def canonical_fixture_payload(fixture: SyntheticFixture) -> dict[str, Any]:
    """Return stable JSON-ready values with explicit ordering and rounding."""
    validate_fixture(fixture)

    def frame_values(frame: pd.DataFrame) -> list[list[float]]:
        return [
            [round(float(value), 12) for value in row]
            for row in frame.to_numpy(dtype=float)
        ]

    return {
        "schema": fixture.schema,
        "seed": fixture.seed,
        "asof": fixture.asof,
        "symbols": list(fixture.close.columns),
        "timestamps": [stamp.isoformat() for stamp in fixture.close.index],
        "close": frame_values(fixture.close),
        "volume": frame_values(fixture.volume),
        "factor_names": list(fixture.factors.columns),
        "factors": frame_values(fixture.factors),
        "weight_names": list(fixture.weights.columns),
        "weights": frame_values(fixture.weights),
        "events": list(fixture.events),
        "expected_outputs": fixture.expected_outputs,
        "numerical_tolerances": fixture.numerical_tolerances,
    }


def canonical_fixture_bytes(fixture: SyntheticFixture) -> bytes:
    return json.dumps(
        canonical_fixture_payload(fixture),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def canonical_fixture_sha256(fixture: SyntheticFixture) -> str:
    return hashlib.sha256(canonical_fixture_bytes(fixture)).hexdigest()
