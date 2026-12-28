"""A long-term target mix and the band around it, as weight bounds for the allocator.

The mix and the band are yours to set (``target_weights`` and ``target_band``). This module
holds no default for either. It reads the mix; the rules are in the core.
"""

from __future__ import annotations

from rfa_core import native as _native


def _number(value: object, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a number")
    try:
        return float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a number") from exc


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
    weights = {a.strip().upper(): _number(w, "target weight") for a, w in target.items()}
    if len(weights) != len(target):
        raise ValueError("target mix must list each asset once")
    if set(assets) - set(weights):
        raise ValueError("target mix leaves out an asset")
    if any(w != 0 for a, w in weights.items() if a not in assets):
        raise ValueError("target mix has an asset outside the universe")
    return _native.target_bounds([weights[a] for a in assets], _number(band, "target band"))


def outside_band(weights: list[float], low: list[float], high: list[float]) -> bool:
    """True when any weight is outside its bounds by more than solver precision."""
    return _native.outside_band(weights, low, high)
