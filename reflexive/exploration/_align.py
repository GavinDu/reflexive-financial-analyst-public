"""Put candidate, baseline and production series on one calendar."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .contracts import ProductionStrategy, StrategyReturns


@dataclass(frozen=True)
class Aligned:
    dates: tuple[str, ...]
    gross: np.ndarray
    turnover: np.ndarray
    net: np.ndarray
    baseline: np.ndarray
    production: dict[str, np.ndarray]
    book: np.ndarray
    dropped_candidate_days: int
    baseline_gross: np.ndarray
    # The candidate's net weight per day, when its flow declares it.
    exposure: np.ndarray | None = None
    # Risk overlays only: the book under the sizing the overlay replaces.
    comparator_gross: np.ndarray | None = None
    comparator_turnover: np.ndarray | None = None


def _pick(series: StrategyReturns, keep: set[str]) -> tuple[np.ndarray, ...]:
    idx = [i for i, d in enumerate(series.dates) if d in keep]
    g = np.asarray(series.gross, dtype=float)[idx]
    t = np.asarray(series.turnover, dtype=float)[idx]
    return g, t, series.net()[idx]


def book_weights(production: Sequence[ProductionStrategy]) -> dict[str, float]:
    """Book weights normalised to one; equal weights if none are given."""
    if not production:
        return {}
    total = sum(p.book_weight for p in production)
    if total <= 0:
        return {p.strategy_id: 1.0 / len(production) for p in production}
    return {p.strategy_id: p.book_weight / total for p in production}


def align(
    candidate: StrategyReturns,
    baseline: StrategyReturns,
    production: Sequence[ProductionStrategy],
    comparator: StrategyReturns | None = None,
) -> Aligned:
    ids = [p.strategy_id for p in production]
    if len(ids) != len(set(ids)):
        raise ValueError("production strategy ids must be unique")
    common = set(candidate.dates) & set(baseline.dates)
    for p in production:
        common &= set(p.returns.dates)
    if comparator is not None:
        common &= set(comparator.dates)
    dates = tuple(d for d in candidate.dates if d in common)
    g, t, net = _pick(candidate, common)
    bg, _, base = _pick(baseline, common)
    exposure = None
    if candidate.exposure is not None:
        exposure = np.array([e for d, e in zip(candidate.dates, candidate.exposure, strict=True)
                             if d in common], dtype=float)
    prod = {p.strategy_id: _pick(p.returns, common)[2] for p in production}
    weights = book_weights(production)
    book = (
        sum(weights[k] * v for k, v in prod.items())
        if prod else np.zeros(len(dates))
    )
    cg = ct = None
    if comparator is not None:
        cg, ct, _ = _pick(comparator, common)
    return Aligned(
        dates=dates, gross=g, turnover=t, net=net, baseline=base,
        production=prod, book=np.asarray(book, dtype=float),
        dropped_candidate_days=len(candidate.dates) - len(dates),
        baseline_gross=bg, exposure=exposure,
        comparator_gross=cg, comparator_turnover=ct,
    )
