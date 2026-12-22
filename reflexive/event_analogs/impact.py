"""How the effect of matched events developed over time, against ordinary days."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..research.selection_bias import holm_adjust
from .contracts import ImpactPath, ImpactPoint, StudyPolicy, finite


def windows(closes: np.ndarray, anchors: Sequence[int], horizon: int) -> np.ndarray:
    """Returns from each anchor close to ``horizon`` sessions later."""
    a = np.asarray(anchors, dtype=int)
    return closes[a + horizon] / closes[a] - 1


def order_range(values: np.ndarray, level: float) -> tuple[float, float, float]:
    """Range that should hold the next case with at least ``level`` odds.

    Uses order statistics: with n separate cases exchangeable with the next
    one, the k-th lowest to k-th highest holds it 1 - 2k/(n+1) of the time.
    No bell curve is assumed. Too few cases give the full spread and its true,
    lower level.
    """
    x = np.sort(np.asarray(values, dtype=float), axis=0)
    n = len(x)
    k = max(1, int(np.floor((n + 1) * (1 - level) / 2 + 1e-9)))
    return x[k - 1], x[n - k], max(0.0, 1 - 2 * k / (n + 1))


def random_anchor_sets(first: int, last: int, n: int, horizon: int, draws: int,
                       rng: np.random.Generator) -> np.ndarray:
    """``draws`` sets of ``n`` random dates whose windows do not overlap either."""
    slots = last - first + 1 - (n - 1) * (horizon - 1)
    if slots < n:
        raise ValueError("the period is too short for this many separate windows")
    picks = np.array([np.sort(rng.choice(slots, n, replace=False)) for _ in range(draws)])
    return first + picks + np.arange(n) * (horizon - 1)


def impact_paths(closes: np.ndarray, instruments: Sequence[str], anchors: Sequence[int],
                 first: int, last: int, policy: StudyPolicy) -> tuple[ImpactPath, ...]:
    """Every instrument's path over the separate episodes.

    ``first`` to ``last`` is the span of anchors that count as ordinary days:
    the period the library covers, so a calm year is not the yardstick for a
    violent one.
    """
    n, h_star = len(anchors), policy.decision_horizon
    rng = np.random.default_rng(policy.seed)
    sets = random_anchor_sets(first, last, n, policy.max_horizon, policy.n_placebo, rng)
    every = np.arange(first, last + 1)
    points: dict[int, list[ImpactPoint]] = {j: [] for j in range(len(instruments))}
    p_values, ratios = [], []
    for h in policy.horizons:
        got = windows(closes, anchors, h)
        normal = windows(closes, every, h)
        fake = windows(closes, sets.ravel(), h).reshape(len(sets), n, -1).mean(axis=1)
        band = np.quantile(fake, [0.05, 0.95], axis=0)
        low, high, level = order_range(got, policy.range_level)
        for j in range(len(instruments)):
            points[j].append(ImpactPoint(
                horizon=h, n=n, n_down=int((got[:, j] < 0).sum()),
                mean=finite(got[:, j].mean()), median=finite(np.median(got[:, j])),
                low=finite(low[j]), high=finite(high[j]), range_level=level,
                normal_mean=finite(normal[:, j].mean()),
                placebo_low=finite(band[0, j]), placebo_high=finite(band[1, j])))
        if h == h_star:
            centre = fake.mean(axis=0)
            gap = np.abs(got.mean(axis=0) - centre)
            beyond = (np.abs(fake - centre) >= gap - 1e-15).sum(axis=0)
            p_values = [(1 + int(b)) / (len(sets) + 1) for b in beyond]
            size = np.abs(normal).mean(axis=0)
            ratios = [finite(a / s) if s > 0 else 0.0
                      for a, s in zip(np.abs(got).mean(axis=0), size, strict=True)]
    adjusted = holm_adjust(p_values)
    out = []
    for j, name in enumerate(instruments):
        unusual = [pt.horizon for pt in points[j] if pt.unusual]
        out.append(ImpactPath(
            instrument=name, points=tuple(points[j]),
            unusual_until=max(unusual) if unusual else None,
            move_size_ratio=ratios[j], p_value=p_values[j], p_adjusted=adjusted[j]))
    return tuple(out)
