"""A long-term target mix and the band around it, as weight bounds for the allocator.

The mix and the band are yours to set (``target_weights`` and ``target_band``). This module
holds no default for either.
"""

from __future__ import annotations

import math


def _fraction(value: object, name: str) -> float:
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a number between 0 and 1")
    return float(value)


def target_bounds(
    assets: list[str], target: object, band: object
) -> tuple[list[float], list[float]]:
    """Lowest and highest weight of each asset around the target mix.

    ``target`` gives every asset its long-term weight and adds up to 1. ``band`` is how far
    a weight may drift before a trade is due (0.05 is five points of the portfolio). An
    asset that the mix leaves out is an error: 0 has to be written down to mean "sell it".
    """
    if type(target) is not dict or any(type(a) is not str for a in target):
        raise ValueError("target mix must map each asset to its weight")
    weights = {a.strip().upper(): _fraction(w, "target weight") for a, w in target.items()}
    drift = _fraction(band, "target band")
    if len(weights) != len(target) or abs(math.fsum(weights.values()) - 1.0) > 1e-6:
        raise ValueError("target mix must list each asset once and add up to 1")
    if set(assets) - set(weights):
        raise ValueError("target mix leaves out an asset")
    if any(w > 0 for a, w in weights.items() if a not in assets):
        raise ValueError("target mix has an asset outside the universe")
    mix = [weights[a] for a in assets]
    return [max(w - drift, 0.0) for w in mix], [min(w + drift, 1.0) for w in mix]


def outside_band(weights: list[float], low: list[float], high: list[float]) -> bool:
    """True when any weight is outside its bounds by more than solver precision."""
    return any(not lo - 1e-6 <= w <= hi + 1e-6 for lo, w, hi in zip(low, weights, high))
